"""The authorization server: people sign in, see what programs ask for, and allow it or not.

``python -m osprey_connectors.v2.authorization_server SETTINGS``, a JSON file with the fields
of :class:`ServerSettings`. The list of writers in it is read again at each decision.

It alone holds the key the broker trusts, and it has no connection to the machine. What it
knows of requests and approvals is gone when it restarts: a program that still waits asks
again, and an authorization given before holds until it ends or somebody stops.
"""

from __future__ import annotations

import asyncio
import hmac
import re
import secrets
import sys
import time
from collections.abc import Awaitable, Callable, Mapping
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Self, cast
from urllib.parse import parse_qs, urlsplit

from authlib.integrations.starlette_client import OAuth, OAuthError
from jinja2 import Environment, FileSystemLoader, StrictUndefined
from pydantic import Field, ValidationError, model_validator
from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.middleware import Middleware
from starlette.middleware.sessions import SessionMiddleware
from starlette.requests import Request as HttpRequest
from starlette.responses import HTMLResponse, RedirectResponse, Response
from starlette.routing import Route

from osprey_connectors.v2._serving import body, json_route, serve, settings
from osprey_connectors.v2.broker import Log, Look, Stop
from osprey_connectors.v2.broker_server import Names, Stopped
from osprey_connectors.v2.broker_writer import HELD_S, Answer, Granted, Waiting
from osprey_connectors.v2.http import HttpReader, HttpService, TokenLogin, authorization
from osprey_connectors.v2.record import FrozenTuple, Record
from osprey_connectors.v2.service import EnvName, Unavailable, read_secret, tls_context
from osprey_connectors.v2.signing import SigningKey
from osprey_connectors.v2.write_watch import Answered, StopFor, StopSaid, Watch, WriteState
from osprey_connectors.v2.writer import (
    Allowed,
    Authorization,
    Declined,
    Request,
    Span,
    beyond,
)

__all__ = ["OidcProvider", "ServerSettings", "authorization_app"]

#: A program asks again and again while it waits. One silent for this long is gone.
_GONE_S = 3 * HELD_S

_MOST_WAITING = 200

_BROKER_DEADLINE_S = 10.0

_SESSION_S = 12 * 3600


class OidcProvider(Record):
    """The sign-in system. ``identity_claim`` is what it calls a person by."""

    issuer: HttpService
    client_id: str
    client_secret_env: EnvName
    identity_claim: str = "sub"


class ServerSettings(Record):
    """``url`` is where people reach this server; ``writers`` are identities of the provider.

    ``watch_token_env`` names the token of the interfaces that may follow this server and
    stop all writes. Without it none may.
    """

    url: str
    broker: HttpService
    provider: OidcProvider
    writers: FrozenTuple[str]
    signing_key: Annotated[Path, Field(strict=False)]
    session_secret_env: EnvName
    watch_token_env: EnvName | None = None
    longest_period_s: Annotated[int, Field(gt=0)]
    log: Annotated[Path, Field(strict=False)]
    host: str
    port: int
    certificate: Annotated[Path | None, Field(strict=False)] = None
    certificate_key: Annotated[Path | None, Field(strict=False)] = None

    @model_validator(mode="after")
    def _encrypted(self) -> Self:
        url = urlsplit(self.url)
        if url.scheme != "https" and url.hostname not in ("localhost", "127.0.0.1"):
            raise ValueError("url must be https: people sign in there")
        if url.path or url.query or url.fragment:
            raise ValueError("url must be a scheme and a host, with no path")
        return self


class _Asked:
    """A request, until and after it is answered."""

    def __init__(self, request: Request) -> None:
        self.request = request
        self.heard = time.monotonic()
        self.answer: asyncio.Future[Granted | Declined] = asyncio.get_running_loop().create_future()


class _Desk:
    """The requests, and the decisions on them."""

    def __init__(self, chosen: ServerSettings, writers: Callable[[], tuple[str, ...]]) -> None:
        self._writers = writers
        self._longest_s = chosen.longest_period_s
        self._key = SigningKey(chosen.signing_key)
        self._broker = HttpReader(chosen.broker)
        self._log = Log(chosen.log)
        self._asked: dict[str, _Asked] = {}
        self._url = chosen.url
        self._changed = asyncio.Event()

    def _change(self) -> None:
        self._changed.set()
        self._changed = asyncio.Event()

    def is_writer(self, person: str) -> bool:
        return person in self._writers()

    def waiting(self) -> list[Request]:
        self._forget()
        return [each.request for each in self._asked.values() if not each.answer.done()]

    def answered(self) -> list[Answered]:
        self._forget()
        return [
            Answered(
                request=request_id,
                answer=said.authorization if isinstance(said, Granted) else said,
            )
            for request_id, asked in self._asked.items()
            if asked.answer.done()
            for said in [asked.answer.result()]
        ]

    async def watch(self, asked: Watch) -> WriteState:
        changed = self._changed  # before the state is read, so that no change is missed
        state = await self._state()
        if state.version == asked.seen:
            with suppress(TimeoutError):
                async with asyncio.timeout(HELD_S):
                    await changed.wait()
            state = await self._state()
        return state

    async def _state(self) -> WriteState:
        look = await self.look()
        return WriteState(
            page=self._url,
            waiting=tuple(self.waiting()),
            answered=tuple(self.answered()),
            in_force=tuple(self.in_force(look.run)) if isinstance(look, Look) else look,
        )

    def in_force(self, run: str) -> list[Authorization]:
        now = datetime.now(UTC)
        return [
            each.authorization
            for each in self._granted()
            if each.authorization.run == run and each.authorization.until > now
        ]

    async def ask(self, request: Request) -> Answer:
        self._forget()
        asked = self._asked.get(request.id)
        if asked is None:
            if held := await self._covering(request):
                return Answer(answer=held)
            if len(self._asked) >= _MOST_WAITING:
                raise HTTPException(503, "too many requests are waiting")
            asked = self._asked.setdefault(request.id, _Asked(request))
            self._change()
        if asked.request != request:
            raise HTTPException(409, "another request had this id")
        asked.heard = time.monotonic()
        try:
            async with asyncio.timeout(HELD_S):
                return Answer(answer=await asyncio.shield(asked.answer))
        except TimeoutError:
            return Answer(answer=Waiting())

    async def look(self, channels: tuple[str, ...] = ()) -> Look | Unavailable:
        return await self._broker.post(
            "look", Names(channels=channels), reply=Look, deadline=_BROKER_DEADLINE_S
        )

    async def allow(
        self,
        request_id: str,
        person: str,
        *,
        run: str,
        channels: Mapping[str, Allowed],
        writes: int | None,
        period_s: int,
    ) -> None:
        """Sign what *person* allows. Raises ``ValueError`` when that cannot be."""
        asked = self._open(request_id, person)
        request = asked.request
        if channels.keys() - request.channels.keys() or not channels:
            raise ValueError("the channels are not those that were asked for")
        for channel, allowed in channels.items():
            if beyond(request.channels[channel], allowed):
                raise ValueError(f"{channel}: this is more than was asked for")
        if request.writes is not None and (writes is None or writes > request.writes):
            raise ValueError("these are more writes than were asked for")
        if not 0 < period_s <= min(request.period_s, self._longest_s):
            raise ValueError("the period is longer than was asked for, or than is allowed here")
        look = await self.look()
        if isinstance(look, Unavailable):
            raise ValueError(f"the broker: {look.reason}")
        if look.run != run:
            raise ValueError("everything was stopped since you opened the page: look again")
        authorization = Authorization(
            id=secrets.token_hex(16),
            machine=look.machine,
            run=run,
            key=request.key,
            channels=channels,
            writes=writes,
            until=datetime.now(UTC) + timedelta(seconds=period_s),
            asked_by=request.asked_by,
            purpose=request.purpose,
            approved_by=person,
        )
        await self._log.add("allowed", request=request.id, **authorization.model_dump(mode="json"))
        if asked.answer.done():
            raise ValueError("somebody else has just answered it")
        signed = self._key.sign(authorization)
        asked.answer.set_result(Granted(authorization=authorization, signed=signed))
        self._change()

    async def decline(self, request_id: str, person: str) -> None:
        asked = self._open(request_id, person)
        asked.answer.set_result(Declined(by=person))
        self._change()
        await self._log.add("declined", request=request_id, by=person)

    async def stop(self, person: str) -> None:
        """Anybody who has signed in may stop."""
        look = await self.look()
        if isinstance(look, Unavailable):
            raise ValueError(f"NOT stopped, the broker: {look.reason}")
        signed = self._key.sign(Stop(run=look.run, by=person))
        said = await self._broker.post("stop", signed, reply=Stopped, deadline=_BROKER_DEADLINE_S)
        if isinstance(said, Unavailable):
            raise ValueError(f"perhaps NOT stopped, the broker: {said.reason}")
        self._change()
        try:
            await self._log.add("stop", by=person)
        except OSError as e:
            raise ValueError(f"stopped, but this server could not record it: {e}") from None

    def _open(self, request_id: str, person: str) -> _Asked:
        if not self.is_writer(person):
            raise ValueError(f"{person} is not one of the writers")
        asked = self._asked.get(request_id)
        if asked is None:
            raise ValueError("nobody is waiting for this request any more")
        if asked.answer.done():
            raise ValueError("it is answered already")
        return asked

    def _granted(self) -> list[Granted]:
        done = [each.answer.result() for each in self._asked.values() if each.answer.done()]
        return [each for each in done if isinstance(each, Granted)]

    async def _covering(self, request: Request) -> Granted | None:
        """What the login already holds for a period, when it allows all that is asked."""
        candidates = [
            each
            for each in self._granted()
            if each.authorization.key == request.key
            and each.authorization.writes is None
            and each.authorization.until > datetime.now(UTC)
            and all(
                channel in each.authorization.channels
                and not beyond(each.authorization.channels[channel], allowed)
                for channel, allowed in request.channels.items()
            )
        ]
        if not candidates:
            return None
        look = await self.look()
        if isinstance(look, Unavailable):
            return None
        held = [each for each in candidates if each.authorization.run == look.run]
        return max(held, key=lambda each: each.authorization.until, default=None)

    def _forget(self) -> None:
        now, silent = datetime.now(UTC), time.monotonic() - _GONE_S
        for request_id, asked in list(self._asked.items()):
            answer = asked.answer.result() if asked.answer.done() else None
            in_force = isinstance(answer, Granted) and answer.authorization.until > now
            if asked.heard < silent and not in_force:
                del self._asked[request_id]


def _request_id(text: str) -> str:
    """*text*, when it can be the id of a request: it becomes part of an address."""
    if not re.fullmatch(r"[0-9a-f]{32}", text):
        raise HTTPException(404)
    return text


def _narrowed(request: Request, form: Mapping[str, str]) -> dict[str, Allowed]:
    """What the form allows of each channel that was asked for."""
    channels: dict[str, Allowed] = {}
    for number, (channel, asked) in enumerate(request.channels.items()):
        if isinstance(asked, Span):
            low, high = form[f"low{number}"], form[f"high{number}"]
            channels[channel] = Span(low=float(low), high=float(high))
        else:
            channels[channel] = asked
    return channels


def authorization_app(path: Path) -> Starlette:
    """The server with the settings in the file at *path*."""
    chosen = settings(ServerSettings, path)
    desk = _Desk(chosen, lambda: settings(ServerSettings, path).writers)
    provider = chosen.provider
    oauth = OAuth()
    oauth.register(
        "provider",
        server_metadata_url=f"{provider.issuer.url}/.well-known/openid-configuration",
        client_id=provider.client_id,
        client_secret=read_secret(provider.client_secret_env),
        client_kwargs={
            "scope": "openid email profile",
            "code_challenge_method": "S256",
            "verify": tls_context(provider.issuer.ca_bundle),
        },
    )
    page = Environment(
        loader=FileSystemLoader(Path(__file__).parent), autoescape=True, undefined=StrictUndefined
    ).get_template("authorization_page.html")

    async def show(
        person: str | None, problem: str | None = None, *, only: str | None = None
    ) -> Response:
        waiting = [each for each in desk.waiting() if only in (None, each.id)] if person else []
        said = [each.answer for each in desk.answered() if each.request == only] if person else []
        names = tuple(dict.fromkeys(name for each in waiting for name in each.channels))
        look = await desk.look(names) if person else None
        running = desk.in_force(look.run) if isinstance(look, Look) else []
        html = page.render(
            person=person,
            writer=person is not None and desk.is_writer(person),
            problem=problem,
            only=only,
            said=said[0] if said else None,
            broker_problem=look.reason if isinstance(look, Unavailable) else None,
            look=look if isinstance(look, Look) else None,
            waiting=waiting,
            running=running,
            longest_s=chosen.longest_period_s,
            is_span=lambda allowed: isinstance(allowed, Span),
        )
        return HTMLResponse(
            html,
            status_code=409 if problem else 200,
            headers={
                "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; "
                "form-action 'self'; frame-ancestors 'none'; base-uri 'none'",
                "Cache-Control": "no-store",
                "Referrer-Policy": "same-origin",
            },
        )

    def signed_in(request: HttpRequest) -> str | None:
        return cast("str | None", request.session.get("person"))

    async def home(request: HttpRequest) -> Response:
        return await show(signed_in(request))

    async def one(request: HttpRequest) -> Response:
        return await show(signed_in(request), only=_request_id(request.path_params["id"]))

    async def login(request: HttpRequest) -> Response:
        request.session.pop("request", None)
        if "request" in request.query_params:
            request.session["request"] = _request_id(request.query_params["request"])
        answer = await oauth.provider.authorize_redirect(request, f"{chosen.url}/callback")
        return cast(Response, answer)

    async def callback(request: HttpRequest) -> Response:
        try:
            token = await oauth.provider.authorize_access_token(request)
        except OAuthError as e:
            return await show(None, f"the sign-in failed: {e.error}")
        claims = cast("Mapping[str, object]", token.get("userinfo") or {})
        person = claims.get(provider.identity_claim)
        if not isinstance(person, str) or not person:
            return await show(None, f"the sign-in names no {provider.identity_claim}")
        if provider.identity_claim == "email" and claims.get("email_verified") is False:
            return await show(None, "the sign-in system has not verified this address")
        back = request.session.get("request")
        request.session.clear()
        request.session["person"] = person
        return RedirectResponse(f"/requests/{back}" if back else "/", status_code=303)

    def decision(
        decide: Callable[[str, dict[str, str]], Awaitable[None]],
    ) -> Callable[[HttpRequest], Awaitable[Response]]:
        """A button of the page, pressed on the page itself by somebody who has signed in."""

        async def route(request: HttpRequest) -> Response:
            if request.headers.get("origin") != chosen.url:
                raise HTTPException(403, "this was not sent from the page")
            person = signed_in(request)
            if person is None:
                return RedirectResponse("/", status_code=303)
            raw = parse_qs((await body(request)).decode(), keep_blank_values=True)
            form = {name: values[0] for name, values in raw.items()}
            only = _request_id(form["id"]) if "id" in form else None
            try:
                await decide(person, form)
            except KeyError as e:
                return await show(person, f"the form lacks {e}", only=only)
            except ValidationError as e:
                return await show(person, e.errors()[0]["msg"], only=only)
            except (ValueError, OSError) as e:
                return await show(person, str(e), only=only)
            return RedirectResponse(f"/requests/{only}" if only else "/", status_code=303)

        return route

    async def allow(person: str, form: dict[str, str]) -> None:
        asked = next((each for each in desk.waiting() if each.id == form["id"]), None)
        if asked is None:
            raise ValueError("nobody is waiting for this request any more")
        await desk.allow(
            asked.id,
            person,
            run=form["run"],
            channels=_narrowed(asked, form),
            writes=int(form["writes"]) if form["writes"] else None,
            period_s=round(float(form["minutes"]) * 60),
        )

    async def decline(person: str, form: dict[str, str]) -> None:
        await desk.decline(form["id"], person)

    async def stop(person: str, _: dict[str, str]) -> None:
        await desk.stop(person)

    async def stop_for(asked: StopFor) -> StopSaid:
        try:
            await desk.stop(f"OSPREY, for {asked.login}")
        except ValueError as e:
            return StopSaid(problem=str(e))
        return StopSaid(problem=None)

    async def logout(request: HttpRequest) -> Response:
        request.session.clear()
        return RedirectResponse("/", status_code=303)

    watching = []
    if chosen.watch_token_env is not None:
        login_header = authorization(TokenLogin(token_env=chosen.watch_token_env))["Authorization"]

        def with_token(
            route: Callable[[HttpRequest], Awaitable[Response]],
        ) -> Callable[[HttpRequest], Awaitable[Response]]:
            async def guarded(request: HttpRequest) -> Response:
                sent = request.headers.get("authorization", "")
                if not hmac.compare_digest(sent.encode(), login_header.encode()):
                    raise HTTPException(401)
                return await route(request)

            return guarded

        watching = [
            Route("/watch", with_token(json_route(Watch, desk.watch)), methods=["POST"]),
            Route("/watch/stop", with_token(json_route(StopFor, stop_for)), methods=["POST"]),
        ]

    return Starlette(
        routes=[
            *watching,
            Route("/", home),
            Route("/login", login),
            Route("/callback", callback),
            Route("/logout", logout, methods=["POST"]),
            Route("/requests", json_route(Request, desk.ask), methods=["POST"]),
            Route("/requests/{id}", one),
            Route("/allow", decision(allow), methods=["POST"]),
            Route("/decline", decision(decline), methods=["POST"]),
            Route("/stop", decision(stop), methods=["POST"]),
        ],
        middleware=[
            Middleware(
                SessionMiddleware,
                secret_key=read_secret(chosen.session_secret_env),
                session_cookie="osprey_authorization",
                max_age=_SESSION_S,
                same_site="lax",
                https_only=chosen.url.startswith("https:"),
            )
        ],
    )


def main() -> None:
    path = Path(sys.argv[1])
    chosen = settings(ServerSettings, path)
    serve(
        authorization_app(path),
        chosen.host,
        chosen.port,
        chosen.certificate,
        chosen.certificate_key,
    )


if __name__ == "__main__":
    main()
