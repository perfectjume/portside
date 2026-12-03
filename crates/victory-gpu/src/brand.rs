//! The names the game's window shows: the product's, which
//! `VICTORY_WINDOW_TITLE` overrides, and the port's ([`LAYER_NAME`]).
//! `victory-hle`'s window hooks put the product's in place of the title's own
//! window text; the frame-rate part, " | Portside 43 fps ...", is added after it.
//! The port is called Portside; it is based on VIctory-NVIDIA (GPL-3.0), whose
//! name stays in the code, the files and the switches (`VICTORY_*`).

use std::sync::OnceLock;

/// The product's name: the window's title bar and the F1 menu's heading.
pub const PRODUCT_NAME: &str = "Grand Theft Auto VI";

/// The port's own name, as the user sees it (the window's frame-rate part,
/// the launcher, the settings' heading).
pub const LAYER_NAME: &str = "Portside";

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
