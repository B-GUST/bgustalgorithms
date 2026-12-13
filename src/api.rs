use crate::algorithms::AlgorithmCatalog;
use crate::store::{AlgorithmConfig, ConfigStore};
use crate::traits::{AlgorithmInput, AlgorithmMetadata, AlgorithmOutput};
use axum::{
    extract::{Extension, Path, State},
    http::StatusCode,
    middleware,
    response::IntoResponse,
    routing::{get, post},
    Json, Router,
};
use bgust_common::auth::{auth_middleware, Claims};
use bgust_common::config::cors_layer;
use serde_json::json;
use std::sync::Arc;
use utoipa::OpenApi;
use utoipa_swagger_ui::SwaggerUi;

#[derive(Clone)]
pub struct AppState {
    pub catalog: Arc<AlgorithmCatalog>,
    pub store: ConfigStore,
}

#[derive(OpenApi)]
#[openapi(
    paths(
        health_check,
        list_algorithms,
        get_algorithm,
        run_algorithm,
        get_configs,
        set_config
    ),
    components(
        schemas(
            AlgorithmMetadata,
            AlgorithmInput,
            AlgorithmOutput,
            AlgorithmConfig
        )
    ),
    tags(
        (name = "bgustalgorithms", description = "Algorithm forge and execution microservice API")
    )
)]
pub struct ApiDoc;

#[utoipa::path(
    get,
    path = "/health",
    responses(
        (status = 200, description = "Service health check", body = serde_json::Value)
    )
)]
pub async fn health_check() -> impl IntoResponse {
    Json(json!({
        "status": "UP",
        "service": "bgustalgorithms",
        "version": env!("CARGO_PKG_VERSION")
    }))
}

#[utoipa::path(
    get,
    path = "/algorithms",
    responses(
        (status = 200, description = "List registered algorithms", body = [AlgorithmMetadata])
    )
)]
pub async fn list_algorithms(State(state): State<AppState>) -> impl IntoResponse {
    let list = state.catalog.list();
    Json(list)
}

#[utoipa::path(
    get,
    path = "/algorithms/{name}",
    responses(
        (status = 200, description = "Get algorithm metadata", body = AlgorithmMetadata),
        (status = 404, description = "Algorithm not found")
    )
)]
pub async fn get_algorithm(
    State(state): State<AppState>,
    Path(name): Path<String>,
) -> impl IntoResponse {
    if let Some(algo) = state.catalog.get(&name) {
        (StatusCode::OK, Json(json!(algo.metadata()))).into_response()
    } else {
        (
            StatusCode::NOT_FOUND,
            Json(json!({"error": format!("Algorithm '{}' not found", name)})),
        )
            .into_response()
    }
}

#[utoipa::path(
    post,
    path = "/algorithms/{name}/run",
    request_body = AlgorithmInput,
    responses(
        (status = 200, description = "Execution result", body = AlgorithmOutput),
        (status = 404, description = "Algorithm not found"),
        (status = 500, description = "Execution failure")
    )
)]
pub async fn run_algorithm(
    State(state): State<AppState>,
    Path(name): Path<String>,
    Json(input): Json<AlgorithmInput>,
) -> impl IntoResponse {
    let algo = match state.catalog.get(&name) {
        Some(a) => a,
        None => {
            return (
                StatusCode::NOT_FOUND,
                Json(json!({"error": format!("Algorithm '{}' not found", name)})),
            )
                .into_response();
        }
    };

    // Offload CPU-bound algorithm execution off the async runtime.
    match tokio::task::spawn_blocking(move || algo.run(input)).await {
        Ok(Ok(output)) => (StatusCode::OK, Json(output)).into_response(),
        Ok(Err(err)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": err.to_string()})),
        )
            .into_response(),
        Err(join_err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": format!("task join error: {}", join_err)})),
        )
            .into_response(),
    }
}

#[utoipa::path(
    get,
    path = "/configs",
    responses(
        (status = 200, description = "List client algorithm configs", body = [AlgorithmConfig])
    )
)]
pub async fn get_configs(
    State(state): State<AppState>,
    Extension(claims): Extension<Claims>,
) -> impl IntoResponse {
    let client_id = claims.client_id.as_deref().unwrap_or(&claims.sub);
    let project_id = claims.project_id.as_deref().unwrap_or("default");
    match state.store.list(client_id, project_id).await {
        Ok(configs) => (StatusCode::OK, Json(configs)).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": e.to_string()})),
        )
            .into_response(),
    }
}

#[utoipa::path(
    post,
    path = "/configs",
    request_body = AlgorithmConfig,
    responses(
        (status = 200, description = "Configuration saved successfully")
    )
)]
pub async fn set_config(
    State(state): State<AppState>,
    Extension(claims): Extension<Claims>,
    Json(mut config): Json<AlgorithmConfig>,
) -> impl IntoResponse {
    // Bind the config to the authenticated tenant to prevent cross-tenant writes.
    config.client_id = claims.client_id.unwrap_or_else(|| claims.sub.clone());
    config.project_id = claims.project_id.unwrap_or_else(|| "default".to_string());
    match state.store.set(config).await {
        Ok(_) => (
            StatusCode::OK,
            Json(json!({"message": "Configuration stored successfully"})),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": e.to_string()})),
        )
            .into_response(),
    }
}

pub fn create_router(state: AppState) -> Router {
    // Routes that require a valid JWT (auth_middleware) to access.
    let protected: Router<AppState> = Router::new()
        .route("/algorithms", get(list_algorithms))
        .route("/algorithms/:name", get(get_algorithm))
        .route("/algorithms/:name/run", post(run_algorithm))
        // Versioned aliases under /v1/algorithms/*
        .route("/v1/algorithms", get(list_algorithms))
        .route("/v1/algorithms/:name", get(get_algorithm))
        .route("/v1/algorithms/:name/run", post(run_algorithm))
        .route("/configs", get(get_configs).post(set_config))
        .route_layer(middleware::from_fn(auth_middleware));

    Router::new()
        .merge(SwaggerUi::new("/docs").url("/api-docs/openapi.json", ApiDoc::openapi()))
        .route("/health", get(health_check))
        .merge(protected)
        .layer(cors_layer())
        .with_state(state)
}
