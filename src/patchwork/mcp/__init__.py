"""M6: the MCP transport.

The second of the registry's two transports. Every tool here is the same ToolSpec the
HTTP route serves, with the same input model, the same permission check and the same
error classification -- because if the transports had separate code paths, the
evaluation that runs over HTTP would stop measuring what the model actually reaches.
"""
