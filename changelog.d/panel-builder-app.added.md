A bundled `panel-builder` app: a person builds a CANOPY screen by chat and
shares it for the screen library as a GitLab merge request or a GitHub pull
request, with the draft screens it embeds or opens and an entry in the
library's menu. A draft with an open request says In review on its row of the
Screens tab's Drafts section, with where it goes and a link to the request.
The demo preset carries it; another deployment adds it with
`osprey init --set 'apps.panel-builder={}'`. Sharing needs a forge, named by
the `PANEL_BUILDER_*` variables; without one, screens are built and
`propose_panel` says which variables to set.
