//! Node storage error types

/// Node storage error type
#[derive(Debug, Clone)]
pub enum StoreError {
    /// Serialization error
    SerializationError(String),
    /// Deserialization error
    DeserializationError(String),
    /// Underlying storage error
    StorageError(String),
    /// Node not found
    NotFound,
    /// Invalid state (e.g., attempting to prove on uncommitted tree)
    InvalidState(String),
}

impl std::fmt::Display for StoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StoreError::SerializationError(msg) => write!(f, "Serialization error: {}", msg),
            StoreError::DeserializationError(msg) => write!(f, "Deserialization error: {}", msg),
            StoreError::StorageError(msg) => write!(f, "Storage error: {}", msg),
            StoreError::NotFound => write!(f, "Node not found"),
            StoreError::InvalidState(msg) => write!(f, "Invalid state: {}", msg),
        }
    }
}

impl std::error::Error for StoreError {}

/// Node storage Result type
pub type Result<T> = std::result::Result<T, StoreError>;
