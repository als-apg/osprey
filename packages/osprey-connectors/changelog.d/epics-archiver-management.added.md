The EPICS Archiver Appliance connector asks the appliance what it holds when
`archiver.settings.management_url` names its management interface:
`get_metadata` and `check_availability` say whether a channel is archived and
whether the appliance still reaches it, and `store_extent` lists the channels
the appliance holds. Without the key every one of those answers stays unknown,
as before.
