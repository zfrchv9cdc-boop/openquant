use thiserror::Error;

/// Errors returned by the native OpenQuant library and CLI.
#[derive(Debug, Error)]
pub enum OpenQuantError {
    #[error("{0}")]
    InvalidArgument(String),
    #[error("{0}")]
    InvalidFormat(String),
    #[error("{0}")]
    AlreadyExists(String),
    #[error("{0}")]
    NotFound(String),
    #[error("{0}")]
    NonFinite(String),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
}

pub type Result<T> = std::result::Result<T, OpenQuantError>;
