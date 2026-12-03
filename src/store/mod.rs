//! Node storage layer
//!
//! Provides error type definitions for HOT tree.

mod error;

// Re-export public API
pub use error::{Result, StoreError};
