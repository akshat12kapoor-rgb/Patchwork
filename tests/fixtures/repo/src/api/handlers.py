def handle_widgets(request):
    if not request.body:
        raise ValueError("empty payload")
    return {"ok": True}
