An install that resolves its dependencies fresh no longer takes
opentelemetry-api 1.46.0. With that release every request of a web service
ended in `TypeError: get_logger() takes 1 positional argument`, raised inside
fastapi, so the auth sidecar and the panel services answered HTTP 500. The
framework now excludes that one release.
