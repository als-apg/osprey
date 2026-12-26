"""Published documentation addresses that runtime messages link.

Runtime refusals and warnings that enforce a documented limit link the page
that states it, and a remedy that needs the guided setup links the setup's
page. The addresses are the published site's, not a deployment's
``web.docs_url``, because these lines reach a terminal or a container log.

The module imports nothing, so :mod:`osprey.port_layout` stays a stdlib-only
leaf.
"""

#: Where the unit's ``Documentation=`` points. The deployment how-to is the page
#: that covers what a host needs before the unit can bring a stack up.
DEPLOY_DOCS_URL: str = "https://als-apg.github.io/osprey/how-to/deploy-a-facility.html"

#: The section of the deployment how-to that states what the multi-user
#: perimeter needs: its own hostname or host:port, one origin, the host network,
#: and a user ceiling.
PERIMETER_LIMITS_URL: str = f"{DEPLOY_DOCS_URL}#perimeter-limits"

#: The guided setup's page. A remedy whose fix is authoring profile blocks sends
#: the operator here.
SETUP_DOCS_URL: str = "https://als-apg.github.io/osprey/getting-started/osprey-install.html"

#: The upgrade's page. A remedy for a repository an older OSPREY wrote links it.
UPGRADE_DOCS_URL: str = "https://als-apg.github.io/osprey/how-to/upgrade-a-deployment.html"

#: The application contract's page. A manifest refused for its ``contract``
#: number links it.
APP_CONTRACT_URL: str = "https://als-apg.github.io/osprey/reference/contracts/app-contract.html"


def setup_remedy(fact: str) -> str:
    """The sentence every remedy that needs the guided setup ends with.

    One action with its link, then the one fact that makes the setup the
    fix, so the surfaces that send an operator there cannot word the same
    advice differently.

    :param fact: A clause with no trailing period, stating what the setup
        does for this operator.
    :return: ``Follow the guided setup at <URL>: <fact>.``
    """
    return f"Follow the guided setup at {SETUP_DOCS_URL}: {fact}."
