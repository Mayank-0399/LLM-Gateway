"""ASGI middleware enforcing request body limits, including chunked requests."""

from starlette.responses import JSONResponse


class RequestSizeLimitMiddleware:
    def __init__(self, app, maximum_bytes: int):
        self.app = app
        self.maximum_bytes = maximum_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("path") != "/v1/chat/completions":
            await self.app(scope, receive, send)
            return

        content_length = next(
            (value for name, value in scope.get("headers", []) if name.lower() == b"content-length"),
            None,
        )
        if content_length is not None:
            try:
                if int(content_length) > self.maximum_bytes:
                    response = JSONResponse(
                        {"error": {"message": "Request too large", "type": "invalid_request_error"}},
                        status_code=413,
                    )
                    await response(scope, receive, send)
                    return
            except ValueError:
                response = JSONResponse(
                    {"error": {"message": "Invalid Content-Length", "type": "invalid_request_error"}},
                    status_code=400,
                )
                await response(scope, receive, send)
                return

        received = 0
        oversized = False

        async def limited_receive():
            nonlocal received, oversized
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.maximum_bytes:
                    oversized = True
                    return {"type": "http.request", "body": b"", "more_body": False}
            return message

        async def limited_send(message):
            if not oversized:
                await send(message)

        await self.app(scope, limited_receive, limited_send)
        if oversized:
            response = JSONResponse(
                {"error": {"message": "Request too large", "type": "invalid_request_error"}},
                status_code=413,
            )
            await response(scope, receive, send)
