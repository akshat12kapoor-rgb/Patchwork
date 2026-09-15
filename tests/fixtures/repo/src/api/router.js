export function registerRoutes(app) {
  app.post('/widgets', handleWidgets);
}

class WidgetRouter {
  dispatch(request) {
    return request;
  }
}
