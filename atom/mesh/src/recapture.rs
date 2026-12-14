//! Stop inference before draining PD workers. Hold through the last streaming frame.
use std::sync::{Arc, Mutex};

use axum::{
    body::Body,
    extract::{Request, State},
    http::StatusCode,
    middleware::Next,
    response::Response,
    Json,
};
use http_body_util::BodyExt;
use serde::Deserialize;
use serde_json::{json, Value};
use uuid::Uuid;

#[derive(Default)]
pub(crate) struct Ingress {
    owner: Option<Uuid>,
    active: usize,
}

pub(crate) type Gate = Arc<Mutex<Ingress>>;

struct Ticket(Gate);

impl Drop for Ticket {
    fn drop(&mut self) {
        self.0.lock().unwrap().active -= 1;
    }
}

pub(crate) async fn admit(
    State(gate): State<Gate>,
    req: Request,
    next: Next,
) -> Result<Response, StatusCode> {
    if matches!(
        req.uri().path(),
        "/health" | "/readiness" | "/liveness" | "/metrics" | "/engine_metrics"
    ) {
        return Ok(next.run(req).await);
    }
    {
        let mut state = gate.lock().unwrap();
        if state.owner.is_some() {
            return Err(StatusCode::SERVICE_UNAVAILABLE);
        }
        state.active += 1;
    }
    let ticket = Ticket(gate);
    let response = next.run(req).await;
    Ok(response.map(|body| {
        Body::new(body.map_frame(move |frame| {
            let _keep = &ticket;
            frame
        }))
    }))
}

#[derive(Deserialize)]
pub(crate) struct Control {
    transaction: Uuid,
    hold: bool,
}

pub(crate) async fn control(
    State(gate): State<Gate>,
    Json(op): Json<Control>,
) -> Result<Json<Value>, StatusCode> {
    let mut state = gate.lock().unwrap();
    if state.owner.is_some_and(|owner| owner != op.transaction) {
        return Err(StatusCode::CONFLICT);
    }
    state.owner = op.hold.then_some(op.transaction);
    Ok(Json(json!({"held": op.hold, "active": state.active})))
}

#[cfg(test)]
mod tests {
    use axum::{middleware::from_fn_with_state, routing::get, Router};
    use tower::ServiceExt;

    use super::*;

    #[tokio::test]
    async fn only_owner_reopens_after_last_body_drops() {
        let gate = Gate::default();
        let app = Router::new()
            .route("/generate", get(|| async { "in flight" }))
            .route_layer(from_fn_with_state(gate.clone(), admit));
        let request = || Request::get("/generate").body(Body::empty()).unwrap();
        let response = app.clone().oneshot(request()).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let owner = Uuid::new_v4();
        let call = |transaction, hold| {
            control(State(gate.clone()), Json(Control { transaction, hold }))
        };
        assert_eq!(call(owner, true).await.unwrap().0["active"], 1);
        assert_eq!(
            call(Uuid::new_v4(), false).await.unwrap_err(),
            StatusCode::CONFLICT
        );
        assert_eq!(
            app.clone().oneshot(request()).await.unwrap().status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
        drop(response);
        assert_eq!(call(owner, true).await.unwrap().0["active"], 0);
        assert_eq!(call(owner, false).await.unwrap().0["held"], false);
        assert_eq!(app.oneshot(request()).await.unwrap().status(), StatusCode::OK);
    }
}
