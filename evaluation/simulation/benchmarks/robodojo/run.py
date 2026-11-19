"""Serve the RoboDojo/XPolicyLab RPC bridge to a UFlow model server."""

import argparse
import asyncio

from .adapter import Model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unnorm-key", required=True)
    parser.add_argument("--model-host", default="127.0.0.1")
    parser.add_argument("--model-port", type=int, default=5694)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=20000)
    parser.add_argument("--execute-horizon", type=int)
    parser.add_argument("--task-name", default="")
    args = parser.parse_args()

    from client_server.ws.model_server import PolicyServer, PolicyServerConfig

    model = Model({"host": args.model_host, "port": args.model_port, "unnorm_key": args.unnorm_key,
                   "execute_horizon": args.execute_horizon, "task_name": args.task_name})
    server = PolicyServer(model, PolicyServerConfig(host=args.host, port=args.port,
                                                    ws_ping_interval_s=None, ws_ping_timeout_s=None))
    asyncio.run(server.serve_forever())


if __name__ == "__main__":
    main()
