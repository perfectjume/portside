//! The name the game's window and the F1 menu show: one constant, which
//! `VICTORY_WINDOW_TITLE` overrides. `victory-hle`'s window hooks put it in
//! place of the title's own window text (the frame-rate part,
//! " | VIctory-NVIDIA 43 fps ...", is added after it as before); the F1 menu
//! (`host/menu.rs`) has it as its heading.

use std::sync::OnceLock;

/// The product's name: the window's title bar and the F1 menu's heading.
pub const PRODUCT_NAME: &str = "Grand Theft Auto VI";

/// The layer's own name, under the product's in the F1 menu.
pub const LAYER_NAME: &str = "VIctory";

/// [`PRODUCT_NAME`], or `VICTORY_WINDOW_TITLE` when that is set and not blank
/// (read once).
pub fn window_title() -> &'static str {
    static TITLE: OnceLock<String> = OnceLock::new();
    TITLE.get_or_init(|| title_from(std::env::var("VICTORY_WINDOW_TITLE").ok().as_deref()))
}

fn title_from(set: Option<&str>) -> String {
    set.map(str::trim).filter(|v| !v.is_empty()).unwrap_or(PRODUCT_NAME).to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_override_wins_unless_blank() {
        assert_eq!(title_from(None), PRODUCT_NAME);
        assert_eq!(title_from(Some("")), PRODUCT_NAME);
        assert_eq!(title_from(Some("   ")), PRODUCT_NAME);
        assert_eq!(title_from(Some(" My Game ")), "My Game");
    }
}
