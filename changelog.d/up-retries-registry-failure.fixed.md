`osprey up` tries an image pull or build again, up to twice, when the registry
answers with a server error, or the connection to it times out or drops in the
middle of a download.
