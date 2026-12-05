//! Shared plumbing for every Portside crate and tool.
//!
//! * [`config`]: where the user's files live (never inside the repository).
//! * [`policy`]: the runtime half of rule #1, refusing to write
//!   game-derived data into the source tree.
//! * [`logging`]: one tracing setup for all binaries.
//! * [`mnk_bindings`]: shared Mouse & Keyboard bindings and UI prompt glyphs.
//! * [`raw_mouse`]: lock-free raw mouse bridge shared across `portside-hle` and `portside-loader`.

pub mod config;
pub mod logging;
pub mod mnk_bindings;
pub mod policy;
pub mod raw_mouse;

pub use config::Config;
pub use policy::{PolicyError, ensure_outside_repo};
