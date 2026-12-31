"""Ray sandboxes (``ray.experimental.sandbox``) as an agent environment.

* ``actor.HarborSandbox``: a Ray actor that owns one gVisor sandbox. It needs only Ray.
* ``harbor_env.RaySandboxEnvironment``: a Harbor environment on that actor. Select it in a
  Harbor trial config with ``environment.import_path``; it needs the ``harbor`` extra.

The harbor and harbor_skycap integrations both use it. It needs Ray >= 2.61 in the job's
environment and on every node. Nodes that host sandboxes also need the tools that Ray's sandbox
docs list: https://docs.ray.io/en/latest/core/sandboxes.html
"""
