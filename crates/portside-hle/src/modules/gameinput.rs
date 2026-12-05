//! `gameinput.dll`: input devices from the host. Gamepads come from XInput
//! (host slots 0-3) and, in the slots XInput leaves empty, from HID
//! ([`playstation`]: DualShock 4, DualSense, DualSense Edge); while none is
//! connected, the keyboard drives one
//! stand-in gamepad (`FALLBACK_BUTTONS`). The keyboard is a device of its own
//! too. A poll thread turns host state into readings (a new one per change)
//! and runs device callbacks on connect and disconnect.
#![allow(non_snake_case)]
// Title code calls these through the objects, passing pointers the real API
// would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::VecDeque;
use std::ffi::c_void;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{
    Condvar, LazyLock, Mutex, MutexGuard, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard,
};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use super::xasync::{E_INVALIDARG, E_NOTIMPL};
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleExport, HleModule};
use portside_core::raw_mouse;

// PS5 pads (DualSense, DualSense Edge) read straight from HID, USB or Bluetooth (from AnyXboxX's Portside copy);
// PS4 pads (DualShock 4) and rumble from FrancescoGelosoEterea/VIscosity (d8db7a0).
#[cfg(any(windows, test))]
mod playstation;

/// Clears all tracked raw-input held keys (called on focus loss / settings menu).
#[cfg(windows)]
pub(crate) fn clear_held_keys() {
    host::clear_held_keys();
}

/// Lock-free virtual-key state query shared with `mnk::sample()`.
#[cfg(windows)]
pub(super) fn is_key_down(vk: u8) -> bool {
    host::is_key_down(vk)
}

/// The keys `PORTSIDE_KEYS` / `PORTSIDE_KEYS_FILE` hold now (empty without
/// them), so `mnk::sample()` presses their bound buttons too: a benchmark
/// driver can get past the title screen and skip cutscenes unattended.
#[cfg(windows)]
pub(super) fn scripted_keys() -> Vec<u8> {
    host::scripted_keys()
}

/// Stops the motors of the PlayStation pads read over HID, before the
/// process ends (XInput pads stop by themselves when it does).
pub(crate) fn stop_rumble() {
    #[cfg(windows)]
    if playstation::stop_rumble() {
        // Their readers send it with their next report.
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
}

/// The documented errors.
pub const DEVICE_DISCONNECTED: HRESULT = 0x838A_0001_u32 as i32;
pub const DEVICE_NOT_FOUND: HRESULT = 0x838A_0002_u32 as i32;
pub const READING_NOT_FOUND: HRESULT = 0x838A_0003_u32 as i32;
pub const REFERENCE_TOO_OLD: HRESULT = 0x838A_0004_u32 as i32;
const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;

/// Input kinds (bits) our devices have.
const KEYBOARD_KIND: u32 = 0x10;
const MOUSE_KIND: u32 = 0x20;
const GAMEPAD_KIND: u32 = 0x4_0000;
/// Device status of a connected device: connected, input enabled.
const STATUS_CONNECTED: u32 = 0x3;
const ASYNC_ENUMERATION: u32 = 1;

/// Gamepad buttons; the title maps each bit to one of its pad buttons.
const MENU: u32 = 0x1;
const VIEW: u32 = 0x2;
const A: u32 = 0x4;
const B: u32 = 0x8;
const X: u32 = 0x10;
const Y: u32 = 0x20;
const UP: u32 = 0x40;
const DOWN: u32 = 0x80;
const LEFT: u32 = 0x100;
const RIGHT: u32 = 0x200;
const LEFT_SHOULDER: u32 = 0x400;
const RIGHT_SHOULDER: u32 = 0x800;
const LEFT_STICK: u32 = 0x1000;
const RIGHT_STICK: u32 = 0x2000;

#[cfg(windows)]
#[path = "mnk.rs"]
pub(super) mod mnk;

/// Devices: host pad slots, the keyboard's stand-in pad, the keyboard.
const PADS: usize = 4;
const FALLBACK: usize = PADS;
const KEYBOARD: usize = PADS + 1;
const MOUSE: usize = PADS + 2;
const DEVICES: usize = PADS + 3;

/// Readings kept per device for next/previous lookups.
const HISTORY: usize = 256;
/// 500 Hz poll cadence (2 ms) prevents camera/input stair-stepping at 240-360 FPS;
/// unchanged polls take only a shared `RwLock::read` and do not block title reads.
const POLL: Duration = Duration::from_millis(2);

/// The keyboard's stand-in gamepad (key, button); README lists it.
/// Sticks: W/A/S/D left, I/J/K/L right; triggers Z and C. The letters are
/// where a US keyboard has them ([`pad_key`]): the same keys under the
/// fingers on every layout (Z/Q/S/D on AZERTY).
const FALLBACK_BUTTONS: [(u8, u32); 14] = [
    (0x1B, MENU), // Esc
    (0x09, VIEW), // Tab
    (0x0D, A),    // Enter
    (0x08, B),    // Backspace
    (b'X', X),
    (b'Y', Y),
    (0x26, UP), // arrows
    (0x28, DOWN),
    (0x25, LEFT),
    (0x27, RIGHT),
    (b'Q', LEFT_SHOULDER),
    (b'E', RIGHT_SHOULDER),
    (b'F', LEFT_STICK),
    (b'H', RIGHT_STICK),
];

/// Where the stand-in pad's letters are on the keyboard: scan code (set 1)
/// and the letter a US layout prints there.
const LETTER_POSITIONS: [(u32, u8); 16] = [
    (0x10, b'Q'),
    (0x11, b'W'),
    (0x12, b'E'),
    (0x15, b'Y'),
    (0x17, b'I'),
    (0x1E, b'A'),
    (0x1F, b'S'),
    (0x20, b'D'),
    (0x21, b'F'),
    (0x23, b'H'),
    (0x24, b'J'),
    (0x25, b'K'),
    (0x26, b'L'),
    (0x2C, b'Z'),
    (0x2D, b'X'),
    (0x2E, b'C'),
];

/// The scan code of the stand-in pad's letter `vk` on a US layout.
fn letter_position(vk: u8) -> Option<u32> {
    LETTER_POSITIONS.iter().find(|(_, letter)| *letter == vk).map(|&(scan, _)| scan)
}

/// Which of the stand-in pad's keys `key` is. A letter key counts by where
/// it is, not by what the layout prints on it: with the virtual key, an
/// AZERTY keyboard had forward on the key marked W, in the bottom row. Other
/// keys (Esc, Enter, the arrows) are the same key on every layout. 0: a
/// letter key in none of the pad's places.
fn pad_key(key: &KeyState) -> u8 {
    match LETTER_POSITIONS.iter().find(|(scan, _)| *scan == key.scan_code) {
        Some(&(_, letter)) => letter,
        None if key.virtual_key.is_ascii_uppercase() => 0,
        None => key.virtual_key,
    }
}

/// A gamepad reading: triggers 0 to 1, sticks -1 to 1 (up positive).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct PadState {
    buttons: u32,
    left_trigger: f32,
    right_trigger: f32,
    left_x: f32,
    left_y: f32,
    right_x: f32,
    right_y: f32,
}

/// One key held down: scan code (0xE0xx when extended), character, key.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct KeyState {
    scan_code: u32,
    code_point: u32,
    virtual_key: u8,
    dead_key: bool,
}

const _: () = assert!(size_of::<KeyState>() == 12 && size_of::<PadState>() == 28);

/// GameInput v0: cumulative motion; scroll axes are not sampled.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct MouseState {
    buttons: u32,
    position_x: i64,
    position_y: i64,
    wheel_x: i64,
    wheel_y: i64,
}
const _: () = assert!(size_of::<MouseState>() == 40);

/// Applies one captured mouse sample. While the F1 settings menu is open,
/// motion deltas are discarded and button bits are cleared while keeping the
/// virtual mouse connected at its last position (so closing the menu causes
/// no camera jump and no disconnect/reconnect churn).
fn apply_mouse_sample(
    mouse: &mut MouseState,
    (dx, dy): (i64, i64),
    buttons: u32,
    menu_open: bool,
) -> MouseState {
    if menu_open {
        mouse.buttons = 0;
    } else {
        mouse.position_x += dx;
        mouse.position_y += dy;
        mouse.buttons = buttons;
    }
    *mouse
}

/// Host input, or a fake in tests.
trait Source: Send {
    fn mouse(&mut self) -> Option<MouseState> { None }
    /// The pad in host slot `slot`, `None` when the slot is empty.
    fn pad(&mut self, slot: usize) -> Option<PadState>;
    /// Keys held down; none while the title's window lacks focus.
    fn keys(&mut self) -> Vec<KeyState>;
    /// Motor speeds: low frequency (left), high frequency (right).
    fn rumble(&mut self, slot: usize, low: u16, high: u16);
}

fn fallback(keys: &[KeyState]) -> PadState {
    #[cfg(windows)]
    if let Some(state) = mnk::sample() {
        return state;
    }
    let on = |vk: u8| {
        if keys.iter().any(|k| pad_key(k) == vk) {
            1.0
        } else {
            0.0
        }
    };
    PadState {
        buttons: FALLBACK_BUTTONS
            .iter()
            .filter(|(vk, _)| on(*vk) != 0.0)
            .fold(0, |all, (_, bit)| all | bit),
        left_trigger: on(b'Z'),
        right_trigger: on(b'C'),
        left_x: on(b'D') - on(b'A'),
        left_y: on(b'W') - on(b'S'),
        right_x: on(b'L') - on(b'J'),
        right_y: on(b'I') - on(b'K'),
    }
}

/// Two pads as one: buttons of both, and of each axis and trigger the one
/// pushed further.
fn merged(a: PadState, b: PadState) -> PadState {
    let further = |x: f32, y: f32| if y.abs() > x.abs() { y } else { x };
    PadState {
        buttons: a.buttons | b.buttons,
        left_trigger: further(a.left_trigger, b.left_trigger),
        right_trigger: further(a.right_trigger, b.right_trigger),
        left_x: further(a.left_x, b.left_x),
        left_y: further(a.left_y, b.left_y),
        right_x: further(a.right_x, b.right_x),
        right_y: further(a.right_y, b.right_y),
    }
}

/// Whether the title sees one pad that is always there, fed by the keyboard
/// and by every host pad (on by default; `PORTSIDE_ONE_PAD=0` shows each host
/// pad as a device of its own, and the stand-in only while there is none).
/// The title keeps to the pad it started with: with the stand-in taken away
/// when a pad was switched on, it showed its controller-disconnected screen
/// until the pad was off again. It also keeps a pad the host lists twice (its
/// own slot and a remapper's) from being two players.
fn one_pad() -> bool {
    std::env::var_os("PORTSIDE_ONE_PAD").is_none_or(|v| v != "0")
}

#[repr(C)]
struct Table<const N: usize>([*const (); N]);
// SAFETY: function addresses only.
unsafe impl<const N: usize> Sync for Table<N> {}

/// The input object; one per hub.
#[repr(C)]
pub struct Object {
    vtable: &'static Table<22>,
    hub: *const Hub,
}

#[repr(C)]
pub struct Device {
    vtable: &'static Table<21>,
    hub: *const Hub,
    index: usize,
    info: DeviceInfo,
}

/// What a device says about itself. The title reads `id` (+0x20); the rest
/// follows the public layout and is zero where we have nothing to say.
#[repr(C)]
#[derive(Default)]
#[allow(dead_code)] // read by title code
struct DeviceInfo {
    size: u32,
    vendor: u16,
    product: u16,
    revision: u16,
    interface: u8,
    collection: u8,
    usage: [u16; 2],
    versions: [u16; 8],
    id: [u8; 32],
    root_id: [u8; 32],
    family: i32,
    capabilities: u32,
    supported_input: u32,
    rumble_motors: u32,
    /// Counts and optional detail pointers.
    rest: [u64; 26],
}

const _: () = assert!(std::mem::offset_of!(DeviceInfo, id) == 0x20);

fn kind(index: usize) -> u32 {
    if index == MOUSE { return MOUSE_KIND; }
    if index == KEYBOARD {
        KEYBOARD_KIND
    } else {
        GAMEPAD_KIND
    }
}

impl Device {
    fn new(index: usize) -> Device {
        let mut id = [0; 32];
        id[..8].copy_from_slice(b"portside");
        id[31] = index as u8 + 1;
        let info = DeviceInfo {
            size: size_of::<DeviceInfo>() as u32,
            id,
            root_id: id,
            supported_input: kind(index),
            // Low and high frequency.
            rumble_motors: if index <= FALLBACK { 0x3 } else { 0 },
            ..Default::default()
        };
        Device {
            vtable: &DEVICE,
            hub: std::ptr::null(),
            index,
            info,
        }
    }

    fn hub(&self) -> &'static Hub {
        // SAFETY: set by `Hub::new`; hubs are never freed.
        unsafe { &*self.hub }
    }
}

#[derive(PartialEq)]
enum Value {
    Mouse(MouseState),
    Pad(PadState),
    Keys(Vec<KeyState>),
}

#[repr(C)]
pub struct Reading {
    vtable: &'static Table<25>,
    refs: AtomicU32,
    device: *const Device,
    sequence: u64,
    timestamp: u64,
    value: Value,
}

impl Reading {
    fn kind(&self) -> u32 {
        match self.value {
            Value::Mouse(_) => MOUSE_KIND,
            Value::Pad(_) => GAMEPAD_KIND,
            Value::Keys(_) => KEYBOARD_KIND,
        }
    }
}

/// A counted reference to a reading.
struct Ref(NonNull<Reading>);

impl Ref {
    fn new(reading: Reading) -> Ref {
        Ref(NonNull::from(Box::leak(Box::new(reading))))
    }

    /// Another reference, for the title.
    fn share(&self) -> *const Reading {
        reading_add_ref(self.0.as_ptr());
        self.0.as_ptr()
    }
}

impl Deref for Ref {
    type Target = Reading;
    fn deref(&self) -> &Reading {
        // SAFETY: we hold a reference, so it is alive.
        unsafe { self.0.as_ref() }
    }
}

impl Drop for Ref {
    fn drop(&mut self) {
        reading_release(self.0.as_ptr());
    }
}

type DeviceCallback = extern "system" fn(u64, *mut c_void, *const Device, u64, u32, u32);

#[derive(Clone, Copy)]
struct Registration {
    token: u64,
    /// One device's address, or 0 for any.
    device: usize,
    kind: u32,
    status: u32,
    context: usize,
    callback: DeviceCallback,
}

impl Registration {
    fn matches(&self, devices: &[Device; DEVICES], index: usize) -> bool {
        kind(index) & self.kind != 0
            && (self.device == 0 || self.device == &devices[index] as *const Device as usize)
    }

    fn event(&self, device: usize, timestamp: u64, current: u32, previous: u32) -> Event {
        Event {
            registration: *self,
            device,
            timestamp,
            current,
            previous,
        }
    }
}

struct Event {
    registration: Registration,
    device: usize,
    timestamp: u64,
    current: u32,
    previous: u32,
}

#[derive(Default)]
struct Slot {
    connected: bool,
    sequence: u64,
    history: VecDeque<Ref>,
}

struct CallbackState {
    callbacks: Vec<Registration>,
    /// Asynchronous enumerations, delivered by the next poll.
    pending: Vec<Event>,
    /// Device callbacks running now: token and thread.
    running: Vec<(u64, ThreadId)>,
}

struct Poller {
    source: Box<dyn Source>,
    /// Last packed `(low as u32) | ((high as u32) << 16)` rumble sent per host pad slot.
    last_rumble: [u32; PADS],
}

pub struct Hub {
    object: Object,
    devices: [Device; DEVICES],
    /// Apart from the state: XInput can be slow, and the title reads
    /// readings every frame.
    source: Mutex<Poller>,
    /// The title sees one pad ([`one_pad`]).
    one_pad: bool,
    /// Lock-free connected flags mirrored from `slots` for `device_status` / `find_by_id`.
    connected: [AtomicBool; DEVICES],
    /// Lock-free desired rumble `(low as u32) | ((high as u32) << 16)` per device;
    /// applied asynchronously by the poll thread only on value change.
    rumble_desired: [AtomicU32; DEVICES],
    /// Per-device reading history; read-heavy on title threads, written only when input changes.
    /// Lock ordering: always acquire `slots` before `callbacks` if both are needed.
    slots: RwLock<[Slot; DEVICES]>,
    /// Fast flag avoiding `callbacks` mutex lock on unchanged polls when no async enumerations wait.
    has_pending: AtomicBool,
    callbacks: Mutex<CallbackState>,
    /// A device callback returned.
    returned: Condvar,
}

fn lock<T: ?Sized>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn read<T: ?Sized>(rw: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    rw.read().unwrap_or_else(PoisonError::into_inner)
}

fn write<T: ?Sized>(rw: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    rw.write().unwrap_or_else(PoisonError::into_inner)
}

fn slot_needs_update(slot: &Slot, value: &Option<Value>) -> bool {
    match value {
        None => slot.connected,
        Some(v) => !slot.connected || slot.history.back().is_none_or(|r| r.value != *v),
    }
}

/// Returns true when any connected physical controller has its right look stick
/// deflected beyond the 5% dead-band threshold.
fn any_hw_pad_look_active(pads: &[Option<PadState>]) -> bool {
    pads.iter()
        .flatten()
        .any(|p| p.right_x.hypot(p.right_y) > 0.05)
}

// SAFETY: the back pointers are set before the hub is shared and never
// change; what changes sits behind locks or is atomic.
unsafe impl Send for Hub {}
// SAFETY: as above.
unsafe impl Sync for Hub {}

static START: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Microseconds, the clock of every timestamp we hand out.
fn now() -> u64 {
    START.elapsed().as_micros() as u64
}

impl Hub {
    fn new(source: Box<dyn Source>, one_pad: bool) -> &'static Hub {
        let hub = Box::into_raw(Box::new(Hub {
            object: Object {
                vtable: &INPUT,
                hub: std::ptr::null(),
            },
            devices: std::array::from_fn(Device::new),
            source: Mutex::new(Poller {
                source,
                last_rumble: [0; PADS],
            }),
            one_pad,
            connected: [const { AtomicBool::new(false) }; DEVICES],
            rumble_desired: [const { AtomicU32::new(0) }; DEVICES],
            slots: RwLock::new(Default::default()),
            has_pending: AtomicBool::new(false),
            callbacks: Mutex::new(CallbackState {
                callbacks: Vec::new(),
                pending: Vec::new(),
                running: Vec::new(),
            }),
            returned: Condvar::new(),
        }));
        // SAFETY: just allocated and never freed; nothing else sees it yet.
        unsafe {
            (*hub).object.hub = hub;
            for device in &mut (*hub).devices {
                device.hub = hub;
            }
            &*hub
        }
    }

    /// A hub over the host's input, polled from now on.
    fn start(source: Box<dyn Source>) -> &'static Hub {
        let hub = Hub::new(source, one_pad());
        hub.poll();
        let _ = std::thread::Builder::new()
            .name("gameinput poll".into())
            .spawn(move || {
                #[cfg(windows)]
                {
                    super::dstorage::pin_to_efficiency_cores("gameinput poll");
                    let pump = host::RawInputPump::init();
                    let mut next_poll = Instant::now() + POLL;
                    loop {
                        let wait_ms = match next_poll.checked_duration_since(Instant::now()) {
                            Some(rem) if !rem.is_zero() => {
                                (rem.as_millis() as u32).max(1).min(POLL.as_millis() as u32)
                            }
                            _ => 0,
                        };
                        pump.wait_and_drain(wait_ms);
                        let now = Instant::now();
                        if now >= next_poll || host::take_raw_dirty() {
                            hub.poll();
                            next_poll = now + POLL;
                        }
                    }
                }
                #[cfg(not(windows))]
                loop {
                    std::thread::sleep(POLL);
                    hub.poll();
                }
            });
        hub
    }

    fn slots_read(&self) -> RwLockReadGuard<'_, [Slot; DEVICES]> {
        read(&self.slots)
    }

    fn slots_write(&self) -> RwLockWriteGuard<'_, [Slot; DEVICES]> {
        write(&self.slots)
    }

    fn callbacks(&self) -> MutexGuard<'_, CallbackState> {
        lock(&self.callbacks)
    }

    /// Reads the host once; device callbacks run on the calling thread.
    fn poll(&self) {
        let (pads, keys, mouse) = {
            let mut poller = lock(&self.source);
            let pads: [_; PADS] = std::array::from_fn(|slot| poller.source.pad(slot));
            let keys = poller.source.keys();
            let mouse = poller.source.mouse();
            // Deliver pending rumble changes asynchronously off the title thread,
            // only when values change and only for already-known connected slots.
            for slot in 0..PADS {
                if pads[slot].is_some() {
                    let wanted = if self.one_pad {
                        self.rumble_desired[FALLBACK].load(Ordering::Relaxed)
                    } else {
                        self.rumble_desired[slot].load(Ordering::Relaxed)
                    };
                    if wanted != poller.last_rumble[slot] {
                        poller.last_rumble[slot] = wanted;
                        poller
                            .source
                            .rumble(slot, wanted as u16, (wanted >> 16) as u16);
                    }
                } else {
                    poller.last_rumble[slot] = 0;
                }
            }
            (pads, keys, mouse)
        };
        // Track physical Xbox/PlayStation right-stick look activity so the direct
        // raw-mouse camera hook yields cleanly whenever a hardware stick is used.
        let hw_look = any_hw_pad_look_active(&pads);
        raw_mouse::set_hw_pad_look_active(hw_look);

        // Compute fallback / M&K state outside slot locks so per-frame title
        // reading queries never block on Win32 window/cursor calls.
        let need_fallback = self.one_pad || pads.iter().all(Option::is_none);
        let fallback_pad = need_fallback.then(|| fallback(&keys));

        // Build per-slot targets (`None` means slot untouched in `one_pad` mode).
        let mut targets: [Option<Option<Value>>; DEVICES] = [const { None }; DEVICES];
        targets[MOUSE] = Some(mouse.map(Value::Mouse));
        if self.one_pad {
            let base = fallback_pad.unwrap_or_default();
            let pad = pads.into_iter().flatten().fold(base, merged);
            targets[FALLBACK] = Some(Some(Value::Pad(pad)));
            targets[KEYBOARD] = Some(Some(Value::Keys(keys)));
        } else {
            for (slot, pad) in pads.into_iter().enumerate() {
                targets[slot] = Some(pad.map(Value::Pad));
            }
            targets[FALLBACK] = Some(fallback_pad.map(Value::Pad));
            targets[KEYBOARD] = Some(Some(Value::Keys(keys)));
        }

        // Fast read-only path: when no device state changed, avoid taking the
        // exclusive write lock on `slots` (so title reads stay completely unblocked).
        let any_change = {
            let slots = self.slots_read();
            (0..DEVICES).any(|i| {
                targets[i]
                    .as_ref()
                    .is_some_and(|target| slot_needs_update(&slots[i], target))
            })
        };
        if !any_change {
            if !self.has_pending.load(Ordering::Acquire) {
                return;
            }
            let events = {
                let mut cb = self.callbacks();
                self.has_pending.store(false, Ordering::Release);
                std::mem::take(&mut cb.pending)
            };
            if !events.is_empty() {
                self.deliver(events);
            }
            return;
        }

        let events = {
            let mut slots = self.slots_write();
            let now = now();
            let mut transitions = [(0usize, false); DEVICES];
            let mut n_transitions = 0usize;
            for (index, target) in targets.into_iter().enumerate() {
                let Some(value) = target else { continue };
                let slot = &mut slots[index];
                let was = slot.connected;
                slot.connected = value.is_some();
                self.connected[index].store(slot.connected, Ordering::Release);
                if let Some(value) = value
                    && (!was || slot.history.back().is_none_or(|r| r.value != value))
                {
                    slot.sequence += 1;
                    if slot.history.len() == HISTORY {
                        slot.history.pop_front();
                    }
                    slot.history.push_back(Ref::new(Reading {
                        vtable: &READING,
                        refs: AtomicU32::new(1),
                        device: &self.devices[index],
                        sequence: slot.sequence,
                        timestamp: now,
                        value,
                    }));
                }
                if was != slot.connected {
                    tracing::info!(device = index, connected = !was, "input device");
                    transitions[n_transitions] = (index, slot.connected);
                    n_transitions += 1;
                }
            }
            if n_transitions == 0 && !self.has_pending.load(Ordering::Acquire) {
                Vec::new()
            } else {
                let mut cb = self.callbacks();
                self.has_pending.store(false, Ordering::Release);
                let mut events = std::mem::take(&mut cb.pending);
                for &(index, is_connected) in &transitions[..n_transitions] {
                    let (current, previous) = if is_connected {
                        (STATUS_CONNECTED, 0)
                    } else {
                        (0, STATUS_CONNECTED)
                    };
                    events.extend(
                        cb.callbacks
                            .iter()
                            .filter(|r| {
                                r.matches(&self.devices, index) && r.status & STATUS_CONNECTED != 0
                            })
                            .map(|r| r.event(index, now, current, previous)),
                    );
                }
                events
            }
        };
        if !events.is_empty() {
            self.deliver(events);
        }
    }

    /// Runs callbacks, never under our lock: they call back into us. One
    /// unregistered since the event was taken does not run, and
    /// `UnregisterCallback` waits for one that runs.
    fn deliver(&self, events: Vec<Event>) {
        if events.is_empty() {
            return;
        }
        let me = std::thread::current().id();
        for e in events {
            let r = e.registration;
            {
                let mut cb = self.callbacks();
                if !cb.callbacks.iter().any(|c| c.token == r.token) {
                    continue;
                }
                cb.running.push((r.token, me));
            }
            (r.callback)(
                r.token,
                r.context as *mut c_void,
                &self.devices[e.device],
                e.timestamp,
                e.current,
                e.previous,
            );
            let mut cb = self.callbacks();
            if let Some(i) = cb.running.iter().position(|&x| x == (r.token, me)) {
                cb.running.swap_remove(i);
            }
            self.returned.notify_all();
        }
    }

    fn index(&self, device: *const Device) -> Option<usize> {
        self.devices.iter().position(|d| std::ptr::eq(d, device))
    }
}

#[cfg(windows)]
fn host() -> Box<dyn Source> {
    Box::new(host::Host::default())
}

#[cfg(not(windows))]
fn host() -> Box<dyn Source> {
    struct Nothing;
    impl Source for Nothing {
        fn pad(&mut self, _: usize) -> Option<PadState> {
            None
        }
        fn keys(&mut self) -> Vec<KeyState> {
            Vec::new()
        }
        fn rumble(&mut self, _: usize, _: u16, _: u16) {}
    }
    Box::new(Nothing)
}

static HUB: LazyLock<&'static Hub> = LazyLock::new(|| Hub::start(host()));

type This = *const Object;
type Out = *mut *const c_void;

/// The DLL's only export (ordinal 1): the input object, static and shared.
pub extern "system" fn GameInputCreate(out: *mut This) -> HRESULT {
    tracing::info!("GameInputCreate");
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes room for a pointer.
    unsafe { out.write(&HUB.object) };
    S_OK
}

fn hub(this: This) -> &'static Hub {
    // SAFETY: `this` is a hub's object; hubs are never freed.
    unsafe { &*(*this).hub }
}

/// Clears a COM out pointer and returns `hr`.
fn fail(out: Out, hr: HRESULT) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(std::ptr::null()) };
    }
    hr
}

/// Gives the title a reference to `reading`, or fails as with none.
fn hand(out: Out, reading: Option<&Ref>) -> HRESULT {
    match reading {
        _ if out.is_null() => E_INVALIDARG,
        Some(reading) => {
            // SAFETY: checked non-null; the title passes room for a pointer.
            unsafe { out.write(reading.share().cast()) };
            S_OK
        }
        None => fail(out, READING_NOT_FOUND),
    }
}

extern "system" fn no_interface(_: *const c_void, _iid: *const c_void, out: Out) -> HRESULT {
    tracing::warn!("input QueryInterface not implemented");
    fail(out, E_NOINTERFACE)
}
/// The input object and devices live as long as the process.
extern "system" fn add_ref(_: *const c_void) -> u32 {
    1
}

extern "system" fn timestamp(_: This) -> u64 {
    now()
}

extern "system" fn current_reading(
    this: This,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    let hub = hub(this);
    let slots = hub.slots_read();
    let newest = |i: usize| {
        slots[i]
            .history
            .back()
            .filter(|r| r.kind() & kind != 0)
    };
    let found = if device.is_null() {
        (0..DEVICES)
            .filter(|&i| slots[i].connected)
            .filter_map(newest)
            .max_by_key(|r| r.timestamp)
    } else {
        match hub.index(device) {
            None => return fail(out, E_INVALIDARG),
            Some(i) if !slots[i].connected => return fail(out, DEVICE_DISCONNECTED),
            Some(i) => newest(i),
        }
    };
    tracing::trace!(
        kind = format_args!("{kind:#x}"),
        device = ?hub.index(device),
        sequence = found.map(|r| r.sequence),
        "current reading"
    );
    hand(out, found)
}

/// The reading after (`forward`) or before `reference` on its device.
fn relative(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
    forward: bool,
) -> HRESULT {
    if reference.is_null() {
        return fail(out, E_INVALIDARG);
    }
    let hub = hub(this);
    // SAFETY: a reading we handed out and the title still holds.
    let reference = unsafe { &*reference };
    // shortcut: with no device given only the reference's device is walked,
    // not every device's readings in time order; the title walks
    // only keyboard readings (one device) and the current pad's previous one.
    let Some(index) = hub.index(reference.device) else {
        return fail(out, E_INVALIDARG);
    };
    if !device.is_null() && !std::ptr::eq(device, reference.device) {
        return fail(out, E_INVALIDARG);
    }
    let slots = hub.slots_read();
    let history = &slots[index].history;
    let Some(oldest) = history.front() else {
        return fail(out, REFERENCE_TOO_OLD);
    };
    if reference.sequence < oldest.sequence {
        return fail(out, REFERENCE_TOO_OLD);
    }
    // Sequences increment strictly by 1 per pushed reading, so `offset` indexes
    // directly into `history` in O(1) instead of linearly scanning up to 256 items.
    let offset = (reference.sequence - oldest.sequence) as usize;
    let wanted = |r: &&Ref| r.kind() & kind != 0;
    let found = if forward {
        let next = offset.saturating_add(1);
        if next < history.len() {
            history.range(next..).find(wanted)
        } else {
            None
        }
    } else if offset == 0 {
        None
    } else {
        let end = offset.min(history.len());
        history.range(..end).rev().find(wanted)
    };
    hand(out, found)
}
extern "system" fn next_reading(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    relative(this, reference, kind, device, out, true)
}
extern "system" fn previous_reading(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    relative(this, reference, kind, device, out, false)
}
/// The device's reading at `time`, among those still kept.
extern "system" fn temporal_reading(
    this: This,
    time: u64,
    device: *const Device,
    out: Out,
) -> HRESULT {
    let hub = hub(this);
    let Some(index) = hub.index(device) else {
        return fail(out, E_INVALIDARG);
    };
    let slots = hub.slots_read();
    let history = &slots[index].history;
    hand(out, history.iter().rev().find(|r| r.timestamp <= time))
}

static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

fn token(out: *mut u64) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(NEXT_TOKEN.fetch_add(1, Ordering::Relaxed)) };
    }
    S_OK
}

// shortcut: reading callbacks never run; the title registers none
// (it polls).
extern "system" fn register_reading(
    _: This,
    _device: *const c_void,
    _kind: u32,
    _threshold: f32,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    tracing::warn!("input reading callbacks are never called");
    token(out)
}

/// Device callbacks run on our poll thread when a device comes or goes.
/// Enumeration reports the devices already there: blocking on the caller's
/// thread before we return (the title registers holding a lock its callback
/// takes again), asynchronous on the next poll.
extern "system" fn register_device(
    this: This,
    device: *const Device,
    kind: u32,
    status: u32,
    enumeration: u32,
    context: *mut c_void,
    callback: Option<DeviceCallback>,
    out: *mut u64,
) -> HRESULT {
    let Some(callback) = callback else {
        return E_INVALIDARG;
    };
    let hub = hub(this);
    let registration = Registration {
        token: NEXT_TOKEN.fetch_add(1, Ordering::Relaxed),
        device: device as usize,
        kind,
        status,
        context: context as usize,
        callback,
    };
    let mut found = Vec::new();
    {
        // Lock ordering: `slots` before `callbacks` (matches `Hub::poll`).
        let slots = hub.slots_read();
        let mut cb = hub.callbacks();
        if enumeration != 0 && status & STATUS_CONNECTED != 0 {
            let now = now();
            found = (0..DEVICES)
                .filter(|&i| slots[i].connected && registration.matches(&hub.devices, i))
                .map(|i| registration.event(i, now, STATUS_CONNECTED, 0))
                .collect();
        }
        tracing::info!(
            kind = format_args!("{kind:#x}"),
            enumeration,
            devices = found.len(),
            "input device callback"
        );
        cb.callbacks.push(registration);
        if enumeration == ASYNC_ENUMERATION {
            cb.pending.append(&mut found);
            if !cb.pending.is_empty() {
                hub.has_pending.store(true, Ordering::Release);
            }
        }
    }
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(registration.token) };
    }
    hub.deliver(found);
    S_OK
}
/// Guide button and keyboard layout callbacks: neither ever changes here.
extern "system" fn register_other(
    _: This,
    _device: *const c_void,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    token(out)
}

fn forget(this: This, token: u64) {
    let hub = hub(this);
    let mut cb = hub.callbacks();
    cb.callbacks.retain(|r| r.token != token);
    cb.pending.retain(|e| e.registration.token != token);
    hub.has_pending
        .store(!cb.pending.is_empty(), Ordering::Release);
}
extern "system" fn stop_callback(this: This, token: u64) {
    forget(this, token);
}
/// Stops the callback, then waits up to `timeout` µs for a call of it that
/// is running; false on time-out, or from inside that callback (it cannot
/// wait for itself), as documented. Either way it is never called again.
extern "system" fn unregister_callback(this: This, token: u64, timeout: u64) -> bool {
    forget(this, token);
    let hub = hub(this);
    let me = std::thread::current().id();
    let deadline = Instant::now().checked_add(Duration::from_micros(timeout));
    let mut cb = hub.callbacks();
    loop {
        let running = cb.running.iter().filter(|r| r.0 == token);
        if running.clone().any(|r| r.1 == me) {
            return false;
        }
        if running.count() == 0 {
            return true;
        }
        cb = match deadline {
            None => hub.returned.wait(cb).unwrap_or_else(PoisonError::into_inner),
            Some(deadline) => {
                let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                    return false;
                };
                let waited = hub.returned.wait_timeout(cb, left);
                waited.unwrap_or_else(PoisonError::into_inner).0
            }
        };
    }
}

/// Dispatcher and aggregate device: no title of ours asks for them.
extern "system" fn create_dispatcher(_: This, out: Out) -> HRESULT {
    tracing::warn!("input dispatcher not implemented");
    fail(out, E_NOTIMPL)
}
extern "system" fn create_aggregate(_: This, _kind: u32, out: Out) -> HRESULT {
    tracing::warn!("aggregate input device not implemented");
    fail(out, E_NOTIMPL)
}
extern "system" fn find_by_id(this: This, id: *const [u8; 32], out: Out) -> HRESULT {
    if id.is_null() || out.is_null() {
        return fail(out, E_INVALIDARG);
    }
    // SAFETY: checked non-null; the title passes a device id.
    let id = unsafe { &*id };
    let h = hub(this);
    match h.devices.iter().find(|d| d.info.id == *id
        && (d.index != MOUSE || h.connected[MOUSE].load(Ordering::Acquire))) {
        Some(device) => {
            // SAFETY: checked non-null.
            unsafe { out.write((device as *const Device).cast()) };
            S_OK
        }
        None => fail(out, DEVICE_NOT_FOUND),
    }
}
/// Lookup by object, platform handle or platform string: our devices have
/// none of these.
extern "system" fn find_device(_: This, _value: *const c_void, out: Out) -> HRESULT {
    fail(out, DEVICE_NOT_FOUND)
}
extern "system" fn enable_oem_device(
    _: This,
    _vendor: u16,
    _product: u16,
    _interface: u8,
    _collection: u8,
) -> HRESULT {
    S_OK
}
extern "system" fn set_focus_policy(_: This, _policy: u32) {}

static INPUT: Table<22> = Table([
    no_interface as *const (),        // 0x00
    add_ref as *const (),             // 0x08 AddRef
    add_ref as *const (),             // 0x10 Release
    timestamp as *const (),           // 0x18
    current_reading as *const (),     // 0x20
    next_reading as *const (),        // 0x28
    previous_reading as *const (),    // 0x30
    temporal_reading as *const (),    // 0x38
    register_reading as *const (),    // 0x40
    register_device as *const (),     // 0x48
    register_other as *const (),      // 0x50 guide button
    register_other as *const (),      // 0x58 keyboard layout
    stop_callback as *const (),       // 0x60
    unregister_callback as *const (), // 0x68
    create_dispatcher as *const (),   // 0x70
    create_aggregate as *const (),    // 0x78
    find_by_id as *const (),          // 0x80
    find_device as *const (),         // 0x88 by object
    find_device as *const (),         // 0x90 by platform handle
    find_device as *const (),         // 0x98 by platform string
    enable_oem_device as *const (),   // 0xa0
    set_focus_policy as *const (),    // 0xa8
]);

extern "system" fn device_info(this: *const Device) -> *const DeviceInfo {
    // SAFETY: one of our devices.
    unsafe { &(*this).info }
}
extern "system" fn device_status(this: *const Device) -> u32 {
    // SAFETY: one of our devices.
    let device = unsafe { &*this };
    if device.hub().connected[device.index].load(Ordering::Acquire) {
        STATUS_CONNECTED
    } else {
        0
    }
}
// shortcut: trigger motors are dropped (XInput has none). The host API that
// drives them without a redistributable is Windows.Gaming.Input (WinRT
// `Gamepad.Vibration`), which needs WinRT bindings this crate lacks outside
// diagnostics builds; the title sends trigger levels in slot 0x50.
extern "system" fn set_rumble(this: *const Device, params: *const [f32; 4]) {
    // SAFETY: one of our devices.
    let device = unsafe { &*this };
    let hub = device.hub();
    let one_pad = hub.one_pad;
    if device.index >= PADS && !(one_pad && device.index == FALLBACK) {
        return;
    }
    let [low, high, ..] = if params.is_null() {
        [0.0; 4]
    } else {
        // SAFETY: checked non-null; four motor levels.
        unsafe { *params }
    };
    let speed = |level: f32| (level.clamp(0.0, 1.0) * f32::from(u16::MAX)) as u16;
    let packed = u32::from(speed(low)) | (u32::from(speed(high)) << 16);
    // Lock-free store: the E-core poll thread applies rumble asynchronously on change.
    let target = if one_pad { FALLBACK } else { device.index };
    hub.rumble_desired[target].store(packed, Ordering::Relaxed);
}
extern "system" fn unsupported<const SLOT: usize>(_: *const c_void) -> HRESULT {
    tracing::warn!(
        slot = format_args!("{SLOT:#x}"),
        "input device method not implemented"
    );
    E_NOTIMPL
}

static DEVICE: Table<21> = Table([
    no_interface as *const (),        // 0x00
    add_ref as *const (),             // 0x08 AddRef
    add_ref as *const (),             // 0x10 Release
    device_info as *const (),         // 0x18
    device_status as *const (),       // 0x20
    unsupported::<0x28> as *const (), // battery
    unsupported::<0x30> as *const (), // force feedback
    unsupported::<0x38> as *const (), //
    unsupported::<0x40> as *const (), //
    unsupported::<0x48> as *const (), // haptics
    set_rumble as *const (),          // 0x50
    unsupported::<0x58> as *const (), // input synchronization
    unsupported::<0x60> as *const (), //
    unsupported::<0x68> as *const (), // power off
    unsupported::<0x70> as *const (), // raw device access
    unsupported::<0x78> as *const (), //
    unsupported::<0x80> as *const (), //
    unsupported::<0x88> as *const (), //
    unsupported::<0x90> as *const (), //
    unsupported::<0x98> as *const (), //
    unsupported::<0xa0> as *const (), //
]);

fn reading<'a>(this: *const Reading) -> &'a Reading {
    // SAFETY: a reading we handed out and the title still holds.
    unsafe { &*this }
}
extern "system" fn reading_add_ref(this: *const Reading) -> u32 {
    reading(this).refs.fetch_add(1, Ordering::Relaxed) + 1
}
extern "system" fn reading_release(this: *const Reading) -> u32 {
    let left = reading(this).refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference is gone; `Ref::new` boxed it.
        drop(unsafe { Box::from_raw(this.cast_mut()) });
    }
    left
}
extern "system" fn input_kind(this: *const Reading) -> u32 {
    reading(this).kind()
}
extern "system" fn sequence_number(this: *const Reading, kind: u32) -> u64 {
    let reading = reading(this);
    if reading.kind() & kind != 0 {
        reading.sequence
    } else {
        0
    }
}
extern "system" fn reading_timestamp(this: *const Reading) -> u64 {
    reading(this).timestamp
}
extern "system" fn reading_device(this: *const Reading, out: *mut *const Device) {
    if !out.is_null() {
        // SAFETY: checked non-null; devices need no reference.
        unsafe { out.write(reading(this).device) };
    }
}
extern "system" fn key_count(this: *const Reading) -> u32 {
    match &reading(this).value {
        Value::Keys(keys) => keys.len() as u32,
        _ => 0,
    }
}
extern "system" fn key_state(this: *const Reading, count: u32, out: *mut KeyState) -> u32 {
    let Value::Keys(keys) = &reading(this).value else {
        return 0;
    };
    if out.is_null() {
        return 0;
    }
    let n = keys.len().min(count as usize);
    // SAFETY: the title passes room for `count` keys.
    unsafe { std::ptr::copy_nonoverlapping(keys.as_ptr(), out, n) };
    n as u32
}
extern "system" fn gamepad_state(this: *const Reading, out: *mut PadState) -> bool {
    match &reading(this).value {
        Value::Pad(state) if !out.is_null() => {
            // SAFETY: checked non-null.
            unsafe { out.write(*state) };
            true
        }
        _ => false,
    }
}
extern "system" fn mouse_state(this: *const Reading, out: *mut MouseState) -> bool {
    if let Value::Mouse(state) = &reading(this).value && !out.is_null() {
        // SAFETY: the caller supplies room for one v0 mouse state.
        unsafe { out.write(*state) };
        return true;
    }
    false
}
/// Kinds our devices do not have: no count, no state.
extern "system" fn nothing(_: *const c_void) -> usize {
    0
}

static READING: Table<25> = Table([
    no_interface as *const (),      // 0x00
    reading_add_ref as *const (),   // 0x08
    reading_release as *const (),   // 0x10
    input_kind as *const (),        // 0x18
    sequence_number as *const (),   // 0x20
    reading_timestamp as *const (), // 0x28
    reading_device as *const (),    // 0x30
    nothing as *const (),           // 0x38 raw report
    nothing as *const (),           // 0x40 controller axes, buttons, switches
    nothing as *const (),           // 0x48
    nothing as *const (),           // 0x50
    nothing as *const (),           // 0x58
    nothing as *const (),           // 0x60
    nothing as *const (),           // 0x68
    key_count as *const (),         // 0x70
    key_state as *const (),         // 0x78
    mouse_state as *const (),       // 0x80 mouse
    nothing as *const (),           // 0x88 touch
    nothing as *const (),           // 0x90
    nothing as *const (),           // 0x98 motion
    nothing as *const (),           // 0xa0 arcade stick
    nothing as *const (),           // 0xa8 flight stick
    gamepad_state as *const (),     // 0xb0
    nothing as *const (),           // 0xb8 racing wheel
    nothing as *const (),           // 0xc0 UI navigation
]);

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "gameinput",
        dlls: &["gameinput.dll"],
        // Titles import it by ordinal only.
        exports: vec![HleExport {
            name: "#1",
            address: GameInputCreate as *const () as usize,
        }],
    }
}

/// Host input: XInput pads, the keyboard via Raw Input (`WM_INPUT`) while our process has focus.
#[cfg(windows)]
mod host {
    use std::time::{Duration, Instant};

    use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, WPARAM};
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::System::Threading::GetCurrentProcessId;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        GetAsyncKeyState, MAPVK_VK_TO_VSC_EX, MAPVK_VSC_TO_VK_EX, MapVirtualKeyW,
    };
    use windows_sys::Win32::UI::Input::XboxController::{
        XINPUT_GAMEPAD, XINPUT_GAMEPAD_A, XINPUT_GAMEPAD_B, XINPUT_GAMEPAD_BACK,
        XINPUT_GAMEPAD_DPAD_DOWN, XINPUT_GAMEPAD_DPAD_LEFT, XINPUT_GAMEPAD_DPAD_RIGHT,
        XINPUT_GAMEPAD_DPAD_UP, XINPUT_GAMEPAD_LEFT_SHOULDER, XINPUT_GAMEPAD_LEFT_THUMB,
        XINPUT_GAMEPAD_RIGHT_SHOULDER, XINPUT_GAMEPAD_RIGHT_THUMB, XINPUT_GAMEPAD_START,
        XINPUT_GAMEPAD_X, XINPUT_GAMEPAD_Y, XINPUT_STATE, XINPUT_VIBRATION, XInputGetState,
        XInputSetState,
    };
    use windows_sys::Win32::UI::Input::{
        GetRawInputData, HRAWINPUT, MOUSE_MOVE_ABSOLUTE, RAWINPUT, RAWINPUTDEVICE, RAWINPUTHEADER,
        RID_INPUT, RIDEV_INPUTSINK, RIM_TYPEKEYBOARD, RIM_TYPEMOUSE, RegisterRawInputDevices,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DefWindowProcW, DispatchMessageW, GetForegroundWindow,
        GetWindowThreadProcessId, HWND_MESSAGE, MSG, MWMO_INPUTAVAILABLE,
        MsgWaitForMultipleObjectsEx, PM_REMOVE, PeekMessageW, QS_ALLINPUT, RI_KEY_BREAK,
        RI_KEY_E0, RI_KEY_E1, RegisterClassW, WM_INPUT, WNDCLASSW,
    };
    use windows_sys::core::w;

    use super::*;

    /// HID Generic Desktop / Mouse & Keyboard usage page and usage ids.
    const HID_USAGE_PAGE_GENERIC: u16 = 0x01;
    const HID_USAGE_GENERIC_MOUSE: u16 = 0x02;
    const HID_USAGE_GENERIC_KEYBOARD: u16 = 0x06;

    /// Lock-free 256-bit virtual-key state updated solely on `WM_INPUT` transitions
    /// (zero syscalls while idle), plus each key's latest set-1 scan code (`0xE0xx`/`0xE1xx`).
    static RAW_INPUT_ACTIVE: AtomicBool = AtomicBool::new(false);
    static RAW_DIRTY: AtomicBool = AtomicBool::new(false);
    static RAW_KEYS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
    static RAW_SCANS: [AtomicU32; 256] = [const { AtomicU32::new(0) }; 256];

    pub(super) fn clear_held_keys() {
        for word in &RAW_KEYS {
            word.store(0, Ordering::Release);
        }
    }

    pub(super) fn take_raw_dirty() -> bool {
        RAW_DIRTY.swap(false, Ordering::AcqRel)
    }

    #[inline]
    fn raw_vk_down(vk: u8) -> bool {
        let idx = usize::from(vk);
        (RAW_KEYS[idx >> 6].load(Ordering::Acquire) & (1u64 << (idx & 63))) != 0
    }

    /// The scripted keys held now (`PORTSIDE_KEYS`, `PORTSIDE_KEYS_FILE`).
    pub(super) fn scripted_keys() -> Vec<u8> {
        scripted()
    }

    /// Lock-free virtual-key check shared with `mnk::sample()`. Disambiguates generic
    /// `VK_SHIFT`/`VK_CONTROL`/`VK_MENU` across left/right raw-input keys, and falls back
    /// to `GetAsyncKeyState` only for mouse buttons (`vk < 0x08`) or when Raw Input failed.
    pub(super) fn is_key_down(vk: u8) -> bool {
        if vk < 0x08 || !RAW_INPUT_ACTIVE.load(Ordering::Acquire) {
            // SAFETY: plain query.
            return unsafe { GetAsyncKeyState(i32::from(vk)) } < 0;
        }
        match vk {
            0x10 => raw_vk_down(0xA0) || raw_vk_down(0xA1),
            0x11 => raw_vk_down(0xA2) || raw_vk_down(0xA3),
            0x12 => raw_vk_down(0xA4) || raw_vk_down(0xA5),
            _ => raw_vk_down(vk),
        }
    }

    /// Normalizes a `RAWKEYBOARD` event to `(virtual_key, scan_code, is_down)`, disambiguating
    /// left/right Shift, Ctrl, and Alt via `RI_KEY_E0` and scan code, and ignoring overrun/fake
    /// `0xFF` events.
    fn decode_raw_key(vkey: u16, make: u16, flags: u16) -> Option<(u8, u32, bool)> {
        if vkey == 0 || vkey >= 0xFF {
            return None;
        }
        let f = u32::from(flags);
        let down = (f & RI_KEY_BREAK) == 0;
        let e0 = (f & RI_KEY_E0) != 0;
        let e1 = (f & RI_KEY_E1) != 0;
        let scan = if e1 {
            0xE100 | u32::from(make & 0xFF)
        } else if e0 {
            0xE000 | u32::from(make & 0xFF)
        } else {
            u32::from(make & 0xFF)
        };
        let vk = match vkey {
            0x10 => {
                // SAFETY: plain scan-code mapping query.
                let mapped = unsafe { MapVirtualKeyW(u32::from(make), MAPVK_VSC_TO_VK_EX) };
                if mapped == 0xA0 || mapped == 0xA1 {
                    mapped as u8
                } else if (make & 0xFF) == 0x36 {
                    0xA1
                } else {
                    0xA0
                }
            }
            0x11 => if e0 { 0xA3 } else { 0xA2 },
            0x12 => if e0 { 0xA5 } else { 0xA4 },
            _ => vkey as u8,
        };
        if !(0x08..=0xFE).contains(&vk) {
            return None;
        }
        Some((vk, scan, down))
    }

    /// Extracts relative `(dx, dy)` mouse counts from a `RAWMOUSE` packet,
    /// ignoring absolute pointer events (tablets/RDP/touch) and zero deltas.
    #[inline]
    fn decode_raw_mouse(us_flags: u16, last_x: i32, last_y: i32) -> Option<(i32, i32)> {
        if (us_flags & MOUSE_MOVE_ABSOLUTE) != 0 || (last_x == 0 && last_y == 0) {
            return None;
        }
        Some((last_x, last_y))
    }

    unsafe extern "system" fn raw_input_wndproc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        if msg == WM_INPUT {
            let mut raw = RAWINPUT::default();
            let mut size = size_of::<RAWINPUT>() as u32;
            // SAFETY: `lparam` is the HRAWINPUT for `WM_INPUT`; `raw` is large enough for keyboard or mouse input.
            let got = unsafe {
                GetRawInputData(
                    lparam as HRAWINPUT,
                    RID_INPUT,
                    (&raw mut raw).cast(),
                    &mut size,
                    size_of::<RAWINPUTHEADER>() as u32,
                )
            };
            if got != u32::MAX {
                match raw.header.dwType {
                    RIM_TYPEKEYBOARD => {
                        // SAFETY: `dwType == RIM_TYPEKEYBOARD` selects the `keyboard` union variant.
                        let kb = unsafe { raw.data.keyboard };
                        if let Some((vk, scan, down)) = decode_raw_key(kb.VKey, kb.MakeCode, kb.Flags) {
                            let idx = usize::from(vk);
                            let bit = 1u64 << (idx & 63);
                            if down {
                                if scan != 0 {
                                    RAW_SCANS[idx].store(scan, Ordering::Relaxed);
                                }
                                let prev = RAW_KEYS[idx >> 6].fetch_or(bit, Ordering::Release);
                                if prev & bit == 0 {
                                    RAW_DIRTY.store(true, Ordering::Release);
                                }
                            } else {
                                let prev = RAW_KEYS[idx >> 6].fetch_and(!bit, Ordering::Release);
                                if prev & bit != 0 {
                                    RAW_DIRTY.store(true, Ordering::Release);
                                }
                            }
                        }
                    }
                    RIM_TYPEMOUSE => {
                        // SAFETY: `dwType == RIM_TYPEMOUSE` selects the `mouse` union variant.
                        let mouse = unsafe { raw.data.mouse };
                        // The F1 menu's clicks and wheel (it reads the cursor itself).
                        // SAFETY: the button fields of the mouse's report.
                        let (flags, data) = unsafe { (mouse.Anonymous.Anonymous.usButtonFlags, mouse.Anonymous.Anonymous.usButtonData) };
                        if flags != 0 {
                            crate::modules::lifecycle::menu_raw_mouse(u32::from(flags), data as i16);
                        }
                        if let Some((dx, dy)) =
                            decode_raw_mouse(mouse.usFlags, mouse.lLastX, mouse.lLastY)
                            && raw_mouse::is_active()
                            && super::mnk::enabled()
                            && !crate::modules::lifecycle::mouse_quiet()
                        {
                            raw_mouse::push_delta(dx, dy);
                            RAW_DIRTY.store(true, Ordering::Release);
                        }
                    }
                    _ => {}
                }
            }
            return 0;
        }
        // SAFETY: default handling for all other messages on our hidden message-only window.
        unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
    }

    /// Hidden `HWND_MESSAGE` window on the poll thread receiving keyboard and mouse `WM_INPUT` events.
    pub(super) struct RawInputPump {
        active: bool,
    }

    impl RawInputPump {
        pub(super) fn init() -> Self {
            // SAFETY: creates a private message-only window on this poll thread and registers
            // background keyboard + mouse Raw Input (`RIDEV_INPUTSINK`) targeting it.
            let (active, mouse_ready) = unsafe {
                let hinstance = GetModuleHandleW(std::ptr::null());
                let class = w!("PortsideRawInputKeyboard");
                let wc = WNDCLASSW {
                    lpfnWndProc: Some(raw_input_wndproc),
                    hInstance: hinstance,
                    lpszClassName: class,
                    ..Default::default()
                };
                let _ = RegisterClassW(&wc);
                let hwnd = CreateWindowExW(
                    0,
                    class,
                    w!(""),
                    0,
                    0,
                    0,
                    0,
                    0,
                    HWND_MESSAGE,
                    std::ptr::null_mut(),
                    hinstance,
                    std::ptr::null(),
                );
                if hwnd.is_null() {
                    (false, false)
                } else {
                    let rids = [
                        RAWINPUTDEVICE {
                            usUsagePage: HID_USAGE_PAGE_GENERIC,
                            usUsage: HID_USAGE_GENERIC_KEYBOARD,
                            dwFlags: RIDEV_INPUTSINK,
                            hwndTarget: hwnd,
                        },
                        RAWINPUTDEVICE {
                            usUsagePage: HID_USAGE_PAGE_GENERIC,
                            usUsage: HID_USAGE_GENERIC_MOUSE,
                            dwFlags: RIDEV_INPUTSINK,
                            hwndTarget: hwnd,
                        },
                    ];
                    let rid_size = size_of::<RAWINPUTDEVICE>() as u32;
                    if RegisterRawInputDevices(rids.as_ptr(), 2, rid_size) != 0 {
                        (true, true)
                    } else {
                        // Fall back cleanly to keyboard-only so keyboard Raw Input never regresses.
                        let kb_ok = RegisterRawInputDevices(rids.as_ptr(), 1, rid_size) != 0;
                        (kb_ok, false)
                    }
                }
            };
            RAW_INPUT_ACTIVE.store(active, Ordering::Release);
            raw_mouse::set_raw_input_ready(mouse_ready);
            portside_gpu::pointer::set_raw_buttons(mouse_ready);
            if mouse_ready {
                tracing::info!("raw input mouse + keyboard registered");
            } else if active {
                tracing::warn!(
                    "Raw Input mouse registration unavailable; keyboard Raw Input active"
                );
            } else {
                tracing::warn!(
                    "Raw Input keyboard registration unavailable; falling back to GetAsyncKeyState"
                );
            }
            Self { active }
        }

        pub(super) fn wait_and_drain(&self, timeout_ms: u32) {
            if !self.active {
                if timeout_ms > 0 {
                    std::thread::sleep(Duration::from_millis(timeout_ms.into()));
                }
                return;
            }
            // SAFETY: waits for any queued message on this thread up to `timeout_ms`, then drains
            // the entire thread queue (`hwnd == null`) so `MsgWaitForMultipleObjectsEx` never spins.
            unsafe {
                let _ = MsgWaitForMultipleObjectsEx(
                    0,
                    std::ptr::null(),
                    timeout_ms,
                    QS_ALLINPUT,
                    MWMO_INPUTAVAILABLE,
                );
                let mut msg = MSG::default();
                while PeekMessageW(&mut msg, std::ptr::null_mut(), 0, 0, PM_REMOVE) != 0 {
                    let _ = DispatchMessageW(&msg);
                }
            }
        }
    }

    /// Asking XInput about an empty slot is slow; look again this often.
    const EMPTY_SLOT_RECHECK: Duration = Duration::from_secs(1);

    const BUTTONS: [(u16, u32); 14] = [
        (XINPUT_GAMEPAD_START, MENU),
        (XINPUT_GAMEPAD_BACK, VIEW),
        (XINPUT_GAMEPAD_A, A),
        (XINPUT_GAMEPAD_B, B),
        (XINPUT_GAMEPAD_X, X),
        (XINPUT_GAMEPAD_Y, Y),
        (XINPUT_GAMEPAD_DPAD_UP, UP),
        (XINPUT_GAMEPAD_DPAD_DOWN, DOWN),
        (XINPUT_GAMEPAD_DPAD_LEFT, LEFT),
        (XINPUT_GAMEPAD_DPAD_RIGHT, RIGHT),
        (XINPUT_GAMEPAD_LEFT_SHOULDER, LEFT_SHOULDER),
        (XINPUT_GAMEPAD_RIGHT_SHOULDER, RIGHT_SHOULDER),
        (XINPUT_GAMEPAD_LEFT_THUMB, LEFT_STICK),
        (XINPUT_GAMEPAD_RIGHT_THUMB, RIGHT_STICK),
    ];

    /// Raw values, no dead zone: titles apply their own.
    pub(super) fn convert(pad: &XINPUT_GAMEPAD) -> PadState {
        let stick = |v: i16| (f32::from(v) / 32767.0).max(-1.0);
        PadState {
            buttons: BUTTONS
                .iter()
                .filter(|(host, _)| pad.wButtons & host != 0)
                .fold(0, |all, (_, bit)| all | bit),
            left_trigger: f32::from(pad.bLeftTrigger) / 255.0,
            right_trigger: f32::from(pad.bRightTrigger) / 255.0,
            left_x: stick(pad.sThumbLX),
            left_y: stick(pad.sThumbLY),
            right_x: stick(pad.sThumbRX),
            right_y: stick(pad.sThumbRY),
        }
    }

    #[derive(Default)]
    pub(super) struct Host {
        empty_until: [Option<Instant>; PADS],
        mouse: MouseState,
        /// The input snapshot for this poll and the HID connection owning each slot.
        pads: [Option<PadState>; PADS],
        hid_slots: [Option<u64>; PADS],
        was_focused: bool,
    }

    impl Host {
        fn xinput(&mut self, slot: usize) -> Option<PadState> {
            if super::mnk::enabled() {
                return None;
            }
            if self.empty_until[slot].is_some_and(|until| Instant::now() < until) {
                return None;
            }
            let mut state = XINPUT_STATE::default();
            // SAFETY: room for the state.
            if unsafe { XInputGetState(slot as u32, &mut state) } != 0 {
                self.empty_until[slot] = Some(Instant::now() + EMPTY_SLOT_RECHECK);
                return None;
            }
            self.empty_until[slot] = None;
            Some(convert(&state.Gamepad))
        }
    }

    impl Source for Host {
        fn mouse(&mut self) -> Option<MouseState> {
            let delta = crate::modules::lifecycle::captured_mouse_delta()?;
            // The F1 menu has the mouse (open, or just closed): the game gets none of it.
            let menu_open = crate::modules::lifecycle::mouse_quiet();
            let buttons = if menu_open {
                0
            } else {
                [0x01, 0x02, 0x04, 0x05, 0x06].into_iter().enumerate()
                    // SAFETY: virtual-key state query.
                    .fold(0, |bits, (i, vk)| bits | ((unsafe { GetAsyncKeyState(vk) } < 0) as u32) << i)
            };
            Some(super::apply_mouse_sample(&mut self.mouse, delta, buttons, menu_open))
        }
        fn pad(&mut self, slot: usize) -> Option<PadState> {
            // XInput first; HID PlayStation pads (PS4 and PS5) take the slots XInput leaves free
            // (`PORTSIDE_DUALSENSE`: 0 off, 1 both).
            if slot == 0 {
                let xinput = std::array::from_fn(|slot| self.xinput(slot));
                self.pads = super::playstation::slots(
                    super::playstation::mode(),
                    xinput,
                    &mut self.hid_slots,
                    super::playstation::pads,
                );
            }
            #[allow(unused_mut)]
            let mut pad = self.pads[slot]?;
            // The scripted keys (`PORTSIDE_KEYS`) also press the first
            // pad's buttons, by the stand-in pad's table: with a real pad
            // connected the stand-in is not there, and a title that listens
            // to the pad (the title's start screen) saw nothing.
            if slot == 0 {
                for vk in scripted() {
                    if let Some(&(_, button)) = super::FALLBACK_BUTTONS.iter().find(|(key, _)| *key == vk) {
                        pad.buttons |= button;
                    }
                }
            }
            Some(pad)
        }

        fn keys(&mut self) -> Vec<KeyState> {
            // The F1 settings menu takes the keyboard while it is shown.
            if portside_gpu::SETTINGS_MENU_OPEN.load(std::sync::atomic::Ordering::Relaxed) {
                clear_held_keys();
                return Vec::new();
            }
            let scripted_down = scripted();
            let is_focused = focused();
            if !is_focused {
                if self.was_focused {
                    clear_held_keys();
                    self.was_focused = false;
                }
                if scripted_down.is_empty() {
                    return Vec::new();
                }
            } else {
                self.was_focused = true;
            }
            if is_focused && RAW_INPUT_ACTIVE.load(Ordering::Acquire) {
                let words = [
                    RAW_KEYS[0].load(Ordering::Acquire) & !0x0007_00FF, // skip < 0x08 and 0x10..=0x12
                    RAW_KEYS[1].load(Ordering::Acquire),
                    RAW_KEYS[2].load(Ordering::Acquire),
                    RAW_KEYS[3].load(Ordering::Acquire) & !(1u64 << 63), // skip 0xFF
                ];
                if scripted_down.is_empty() && words == [0; 4] {
                    return Vec::new();
                }
                let mut out: Vec<KeyState> = scripted_down
                    .iter()
                    .map(|&vk| KeyState {
                        scan_code: super::letter_position(vk).unwrap_or_else(|| {
                            // SAFETY: plain query.
                            unsafe { MapVirtualKeyW(u32::from(vk), MAPVK_VK_TO_VSC_EX) }
                        }),
                        virtual_key: vk,
                        ..Default::default()
                    })
                    .collect();
                for (w_idx, mut mask) in words.into_iter().enumerate() {
                    while mask != 0 {
                        let bit = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        let vk = (w_idx * 64 + bit) as u8;
                        if scripted_down.contains(&vk) {
                            continue;
                        }
                        let mut scan = RAW_SCANS[usize::from(vk)].load(Ordering::Relaxed);
                        if scan == 0 {
                            // SAFETY: plain query.
                            scan = unsafe { MapVirtualKeyW(u32::from(vk), MAPVK_VK_TO_VSC_EX) };
                        }
                        out.push(KeyState {
                            scan_code: scan,
                            virtual_key: vk,
                            ..Default::default()
                        });
                    }
                }
                return out;
            }
            let mut down = scripted_down;
            let scripted_keys = down.len();
            if is_focused {
                // Fallback when Raw Input is unavailable (e.g. headless test environments).
                let held: Vec<u8> = (0x08..=0xFE_u8)
                    .filter(|vk| !(0x10..=0x12).contains(vk) && !down.contains(vk))
                    // SAFETY: plain queries.
                    .filter(|&vk| unsafe { GetAsyncKeyState(i32::from(vk)) } < 0)
                    .collect();
                down.extend(held);
            }
            down.into_iter()
                .enumerate()
                .map(|(i, vk)| KeyState {
                    // A scripted letter is the stand-in pad's key of that
                    // name, where a US layout has it (`pad_key`).
                    scan_code: Some(vk).filter(|_| i < scripted_keys).and_then(super::letter_position).unwrap_or_else(|| {
                        // SAFETY: plain query.
                        unsafe { MapVirtualKeyW(u32::from(vk), MAPVK_VK_TO_VSC_EX) }
                    }),
                    virtual_key: vk,
                    // shortcut: no characters (code point 0);
                    // the title reads scan codes and virtual keys only.
                    ..Default::default()
                })
                .collect()
        }

        fn rumble(&mut self, slot: usize, low: u16, high: u16) {
            // A slot a HID pad has is one XInput left empty.
            if let Some(id) = self.hid_slots[slot] {
                super::playstation::rumble(id, low, high);
                return;
            }
            let speeds = XINPUT_VIBRATION {
                wLeftMotorSpeed: low,
                wRightMotorSpeed: high,
            };
            // SAFETY: a valid vibration; an empty slot just fails.
            unsafe { XInputSetState(slot as u32, &speeds) };
        }
    }

    /// A scripted key's virtual key: a letter, a digit, or `Enter`, `Esc`,
    /// `Tab`, `Back`, `Up`, `Down`, `Left`, `Right`.
    fn key_code(name: &str) -> Option<u8> {
        Some(match name.trim() {
            "Enter" => 0x0D,
            "Esc" => 0x1B,
            "Tab" => 0x09,
            "Back" => 0x08,
            "Up" => 0x26,
            "Down" => 0x28,
            "Left" => 0x25,
            "Right" => 0x27,
            k if k.len() == 1 && k.as_bytes()[0].is_ascii_alphanumeric() => k.as_bytes()[0].to_ascii_uppercase(),
            _ => return None,
        })
    }

    /// Debugging aid: `PORTSIDE_KEYS=<seconds>:<key>,...` holds each key for
    /// 0.2 s that long after input starts (`<from>-<to>:<key>`: all that
    /// time), with or without focus. Keys as [`key_code`] names them (the
    /// stand-in pad's table maps them to buttons). Also the keys of
    /// [`live`] (`PORTSIDE_KEYS_FILE`).
    fn scripted() -> Vec<u8> {
        static SCRIPT: LazyLock<(Instant, Vec<(Duration, Duration, u8)>)> = LazyLock::new(|| {
            let list = std::env::var("PORTSIDE_KEYS").unwrap_or_default();
            let keys = list.split(',').filter_map(|entry| {
                let (at, key) = entry.split_once(':')?;
                let vk = key_code(key)?;
                let time = |t: &str| Duration::try_from_secs_f64(t.trim().parse().ok()?).ok();
                let (from, to) = match at.split_once('-') {
                    Some((from, to)) => (time(from)?, time(to)?),
                    None => (time(at)?, time(at)? + Duration::from_millis(200)),
                };
                Some((from, to, vk))
            });
            (Instant::now(), keys.collect())
        });
        let (start, keys) = &*SCRIPT;
        let live_keys = live();
        if keys.is_empty() {
            return live_keys;
        }
        let now = start.elapsed();
        let mut down: Vec<u8> = keys
            .iter()
            .filter(|&&(from, to, _)| (from..to).contains(&now))
            .map(|&(_, _, vk)| vk)
            .collect();
        for vk in live_keys {
            if !down.contains(&vk) {
                down.push(vk);
            }
        }
        down
    }

    /// A key [`live`] holds: from `from` for `hold`.
    struct LiveKey {
        from: Instant,
        hold: Duration,
        vk: u8,
    }

    /// One line of `PORTSIDE_KEYS_FILE`: `<key> [<hold s> [<after s>]]`, held
    /// 0.2 s by default, starting `after` seconds after it is read (0 by
    /// default). `None` for a line that says nothing of the kind.
    fn live_line(line: &str, read: Instant) -> Option<LiveKey> {
        let mut words = line.split_whitespace();
        let vk = key_code(words.next()?)?;
        let mut seconds = || words.next().and_then(|w| w.parse::<f64>().ok()).and_then(|s| Duration::try_from_secs_f64(s).ok());
        let hold = seconds().unwrap_or(Duration::from_millis(200)).min(Duration::from_secs(60));
        let after = seconds().unwrap_or_default().min(Duration::from_secs(600));
        Some(LiveKey { from: read + after, hold, vk })
    }

    /// Debugging aid for a driver outside the process:
    /// `PORTSIDE_KEYS_FILE=<file>`, a text file the driver appends lines to
    /// while the title runs, each `<key> [<hold seconds> [<after seconds>]]`
    /// (keys as [`key_code`] names them), e.g. `Enter`, `W 3` (walk ahead for
    /// three seconds) or `Enter 0.2 5`. A thread of ours reads what was
    /// appended every 50 ms; lines in the file before the run are skipped.
    /// With or without focus, as [`scripted`]. The keys held now.
    fn live() -> Vec<u8> {
        use std::io::{Read, Seek, SeekFrom};
        use std::sync::{Mutex, OnceLock};
        static KEYS: Mutex<Vec<LiveKey>> = Mutex::new(Vec::new());
        static LIVE_NONEMPTY: AtomicBool = AtomicBool::new(false);
        static LIVE_ENABLED: OnceLock<bool> = OnceLock::new();
        let enabled = *LIVE_ENABLED.get_or_init(|| {
            let Some(path) = std::env::var_os("PORTSIDE_KEYS_FILE") else { return false };
            tracing::info!(file = %std::path::Path::new(&path).display(), "keys are read from a file as it grows (PORTSIDE_KEYS_FILE)");
            let _ = std::thread::Builder::new().name("portside-keys-file".into()).spawn(move || {
                crate::modules::dstorage::pin_to_efficiency_cores("portside-keys-file");
                // Skip what is there already.
                let mut at = std::fs::metadata(&path).map_or(0, |m| m.len());
                let mut rest = String::new();
                loop {
                    std::thread::sleep(Duration::from_millis(50));
                    let Ok(mut file) = std::fs::File::open(&path) else { continue };
                    let len = file.metadata().map_or(0, |m| m.len());
                    if len < at {
                        // Emptied or replaced: read it from the start.
                        at = 0;
                        rest.clear();
                    }
                    if len == at || file.seek(SeekFrom::Start(at)).is_err() {
                        continue;
                    }
                    let mut bytes = Vec::new();
                    let Ok(n) = file.read_to_end(&mut bytes) else { continue };
                    at += n as u64;
                    rest.push_str(&String::from_utf8_lossy(&bytes));
                    let read = Instant::now();
                    // Whole lines only; a line still being written waits.
                    let Some(end) = rest.rfind('\n') else { continue };
                    let lines: String = rest.drain(..=end).collect();
                    let mut keys = KEYS.lock().unwrap_or_else(|e| e.into_inner());
                    let mut added = false;
                    for line in lines.lines().filter(|l| !l.trim().is_empty()) {
                        match live_line(line, read) {
                            Some(key) => {
                                keys.push(key);
                                added = true;
                            }
                            None => tracing::warn!(line, "PORTSIDE_KEYS_FILE: not a key line"),
                        }
                    }
                    if added {
                        LIVE_NONEMPTY.store(true, Ordering::Release);
                    }
                }
            });
            true
        });
        if !enabled || !LIVE_NONEMPTY.load(Ordering::Acquire) {
            return Vec::new();
        }
        let now = Instant::now();
        let mut keys = KEYS.lock().unwrap_or_else(|e| e.into_inner());
        keys.retain(|k| now < k.from + k.hold);
        if keys.is_empty() {
            LIVE_NONEMPTY.store(false, Ordering::Release);
            return Vec::new();
        }
        keys.iter().filter(|k| k.from <= now).map(|k| k.vk).collect()
    }

    #[test]
    fn live_key_lines() {
        let t = Instant::now();
        let k = live_line("Enter", t).unwrap();
        assert_eq!((k.vk, k.from, k.hold), (0x0D, t, Duration::from_millis(200)));
        let k = live_line("  w 3  ", t).unwrap();
        assert_eq!((k.vk, k.hold), (b'W', Duration::from_secs(3)));
        let k = live_line("Up 0.5 2", t).unwrap();
        assert_eq!((k.vk, k.from, k.hold), (0x26, t + Duration::from_secs(2), Duration::from_millis(500)));
        // Holds are kept to a minute; unknown keys and bad numbers say nothing or fall back.
        assert_eq!(live_line("S 999", t).unwrap().hold, Duration::from_secs(60));
        assert_eq!(live_line("D x", t).unwrap().hold, Duration::from_millis(200));
        assert!(live_line("Shift", t).is_none());
        assert!(live_line("", t).is_none());
    }

    /// The foreground window is one of ours (the title's or our fallback).
    fn focused() -> bool {
        let mut process = 0;
        // SAFETY: plain queries; a null window gives process 0.
        unsafe {
            GetWindowThreadProcessId(GetForegroundWindow(), &mut process);
            process == GetCurrentProcessId()
        }
    }

    #[test]
    fn host_pads_convert_to_console_pads() {
        let pad = XINPUT_GAMEPAD {
            wButtons: XINPUT_GAMEPAD_A | XINPUT_GAMEPAD_START | XINPUT_GAMEPAD_DPAD_LEFT,
            bLeftTrigger: 255,
            sThumbLX: -32768,
            sThumbLY: 32767,
            ..Default::default()
        };
        let state = convert(&pad);
        assert_eq!(state.buttons, A | MENU | LEFT);
        assert_eq!(
            (
                state.left_trigger,
                state.left_x,
                state.left_y,
                state.right_x
            ),
            (1.0, -1.0, 1.0, 0.0)
        );
    }

    #[test]
    fn raw_keyboard_disambiguates_modifiers_and_extended_keys() {
        // Left vs right Shift
        assert_eq!(decode_raw_key(0x10, 0x2A, 0), Some((0xA0, 0x2A, true)));
        assert_eq!(decode_raw_key(0x10, 0x36, RI_KEY_BREAK as u16), Some((0xA1, 0x36, false)));
        // Left vs right Ctrl / Alt via RI_KEY_E0
        assert_eq!(decode_raw_key(0x11, 0x1D, 0), Some((0xA2, 0x1D, true)));
        assert_eq!(decode_raw_key(0x11, 0x1D, RI_KEY_E0 as u16), Some((0xA3, 0xE01D, true)));
        assert_eq!(decode_raw_key(0x12, 0x38, 0), Some((0xA4, 0x38, true)));
        assert_eq!(decode_raw_key(0x12, 0x38, RI_KEY_E0 as u16), Some((0xA5, 0xE038, true)));
        // Extended arrow key & Pause (RI_KEY_E1)
        assert_eq!(decode_raw_key(0x27, 0x4D, RI_KEY_E0 as u16), Some((0x27, 0xE04D, true)));
        assert_eq!(decode_raw_key(0x13, 0x1D, RI_KEY_E1 as u16), Some((0x13, 0xE11D, true)));
        // Fake/overrun 0xFF and 0 are ignored.
        assert_eq!(decode_raw_key(0xFF, 0x2A, 0), None);
        assert_eq!(decode_raw_key(0, 0x11, 0), None);
    }

    #[test]
    fn raw_mouse_skips_absolute_and_zero_deltas() {
        assert_eq!(decode_raw_mouse(0, 12, -5), Some((12, -5)));
        assert_eq!(decode_raw_mouse(0, 0, 3), Some((0, 3)));
        assert_eq!(decode_raw_mouse(0, 0, 0), None);
        assert_eq!(decode_raw_mouse(MOUSE_MOVE_ABSOLUTE, 500, 300), None);
        assert_eq!(decode_raw_mouse(MOUSE_MOVE_ABSOLUTE | 0x0002, -4, 7), None);
    }

    #[test]
    fn hw_pad_look_detection_uses_right_stick_hypot() {
        let centered = [
            Some(PadState {
                right_x: 0.03,
                right_y: 0.03,
                ..Default::default()
            }),
            None,
        ];
        assert!(!any_hw_pad_look_active(&centered));

        let tilted = [
            None,
            Some(PadState {
                right_x: 0.04,
                right_y: 0.04, // hypot ~0.0566 > 0.05
                ..Default::default()
            }),
        ];
        assert!(any_hw_pad_look_active(&tilted));
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::HleResolver;
    use crate::HostPolicy;
    use portside_loader::Provenance;
    use portside_pe::ImportSymbol;

    #[derive(Default)]
    struct FakeHost {
        mouse: Option<MouseState>,
        pads: [Option<PadState>; PADS],
        keys: Vec<KeyState>,
        rumble: Vec<(usize, u16, u16)>,
    }

    struct Fake(Arc<Mutex<FakeHost>>);

    impl Source for Fake {
        fn mouse(&mut self) -> Option<MouseState> { self.0.lock().unwrap().mouse }
        fn pad(&mut self, slot: usize) -> Option<PadState> {
            self.0.lock().unwrap().pads[slot]
        }
        fn keys(&mut self) -> Vec<KeyState> {
            self.0.lock().unwrap().keys.clone()
        }
        fn rumble(&mut self, slot: usize, low: u16, high: u16) {
            self.0.lock().unwrap().rumble.push((slot, low, high));
        }
    }

    fn fake() -> (&'static Hub, Arc<Mutex<FakeHost>>) {
        fake_with(false)
    }

    fn fake_with(one_pad: bool) -> (&'static Hub, Arc<Mutex<FakeHost>>) {
        let host = Arc::new(Mutex::new(FakeHost::default()));
        let hub = Hub::new(Box::new(Fake(Arc::clone(&host))), one_pad);
        hub.poll();
        (hub, host)
    }

    fn key(virtual_key: u8) -> KeyState {
        KeyState {
            scan_code: letter_position(virtual_key).unwrap_or(u32::from(virtual_key) + 0x100),
            virtual_key,
            ..Default::default()
        }
    }

    fn slot<F: Copy, T>(object: *const T, offset: usize) -> F {
        // SAFETY: our objects start with their table, which has the slot.
        let f = unsafe { *(*(object as *const *const *const ())).add(offset / 8) };
        // SAFETY: the caller names the slot's signature.
        unsafe { std::mem::transmute_copy(&f) }
    }

    /// Device callbacks seen: device index, current and previous status.
    type Log = Mutex<Vec<(usize, u32, u32)>>;

    extern "system" fn record(
        _token: u64,
        context: *mut c_void,
        device: *const Device,
        _timestamp: u64,
        current: u32,
        previous: u32,
    ) {
        // SAFETY: the test passes its log and one of the hub's devices.
        let (log, index) = unsafe { (&*(context as *const Log), (*device).index) };
        log.lock().unwrap().push((index, current, previous));
    }

    fn register(hub: &Hub, kind: u32, enumeration: u32, log: &Log) -> u64 {
        type Register = extern "system" fn(
            This,
            *const Device,
            u32,
            u32,
            u32,
            *mut c_void,
            Option<DeviceCallback>,
            *mut u64,
        ) -> HRESULT;
        let mut token = 0;
        let context = log as *const Log as *mut c_void;
        let register = slot::<Register, _>(&hub.object, 0x48);
        let hr = register(
            &hub.object,
            std::ptr::null(),
            kind,
            1,
            enumeration,
            context,
            Some(record),
            &mut token,
        );
        assert_eq!(hr, S_OK);
        assert_ne!(token, 0);
        token
    }

    fn result(hr: HRESULT, out: *const c_void) -> Result<*const Reading, HRESULT> {
        if hr == S_OK {
            Ok(out.cast())
        } else {
            assert!(out.is_null());
            Err(hr)
        }
    }

    fn current(hub: &Hub, kind: u32, device: usize) -> Result<*const Reading, HRESULT> {
        type Current = extern "system" fn(This, u32, *const Device, Out) -> HRESULT;
        let mut out = std::ptr::null();
        let hr = slot::<Current, _>(&hub.object, 0x20)(
            &hub.object,
            kind,
            &hub.devices[device],
            &mut out,
        );
        result(hr, out)
    }

    fn walk(hub: &Hub, offset: usize, from: *const Reading) -> Result<*const Reading, HRESULT> {
        type Walk = extern "system" fn(This, *const Reading, u32, *const Device, Out) -> HRESULT;
        let mut out = std::ptr::null();
        let device = reading(from).device;
        let hr =
            slot::<Walk, _>(&hub.object, offset)(&hub.object, from, GAMEPAD_KIND, device, &mut out);
        result(hr, out)
    }

    fn pad(reading: *const Reading) -> PadState {
        let mut state = PadState::default();
        let get =
            slot::<extern "system" fn(*const Reading, *mut PadState) -> bool, _>(reading, 0xb0);
        assert!(get(reading, &mut state));
        state
    }

    fn stamp(reading: *const Reading) -> (u64, u64) {
        let time = slot::<extern "system" fn(*const Reading) -> u64, _>(reading, 0x28);
        let sequence = slot::<extern "system" fn(*const Reading, u32) -> u64, _>(reading, 0x20);
        (time(reading), sequence(reading, GAMEPAD_KIND))
    }

    fn release(reading: *const Reading) {
        slot::<extern "system" fn(*const Reading) -> u32, _>(reading, 0x10)(reading);
    }

    #[test]
    fn ordinal_one_resolves_to_create() {
        let r = HleResolver::new(HostPolicy::none());
        assert_eq!(
            r.classify("GameInput.dll", &ImportSymbol::Ordinal(1)),
            Some(Provenance::Hle)
        );
        assert_eq!(r.classify("GameInput.dll", &ImportSymbol::Ordinal(2)), None);
    }

    #[test]
    fn mouse_readings_connect_and_disconnect_in_both_pad_modes() {
        for one_pad in [false, true] {
            let (hub, host) = fake_with(one_pad);
            let log = Log::default();
            register(hub, MOUSE_KIND, 2, &log);
            assert!(log.lock().unwrap().is_empty());
            let sample = MouseState { position_x: 30, position_y: -12, buttons: 1, ..Default::default() };
            host.lock().unwrap().mouse = Some(sample);
            hub.poll();
            let r = current(hub, MOUSE_KIND, MOUSE).unwrap();
            let mut got = MouseState::default();
            let get = slot::<extern "system" fn(*const Reading, *mut MouseState) -> bool, _>(r, 0x80);
            assert!(get(r, &mut got));
            assert_eq!(got, sample);
            assert!(!get(r, std::ptr::null_mut()));
            release(r);
            host.lock().unwrap().mouse = None;
            hub.poll();
            assert_eq!(current(hub, MOUSE_KIND, MOUSE), Err(DEVICE_DISCONNECTED));
            assert_eq!(*log.lock().unwrap(), [(MOUSE, STATUS_CONNECTED, 0), (MOUSE, 0, STATUS_CONNECTED)]);
        }
    }

    #[test]
    fn mouse_motion_and_buttons_are_suppressed_while_settings_menu_is_open() {
        let mut mouse = MouseState::default();
        let active = apply_mouse_sample(&mut mouse, (12, -5), 0b11, false);
        assert_eq!(active, MouseState { position_x: 12, position_y: -5, buttons: 0b11, ..Default::default() });

        // Opening the F1 menu drops motion deltas and clears buttons while keeping position.
        let paused = apply_mouse_sample(&mut mouse, (40, 25), 0b01, true);
        assert_eq!(paused, MouseState { position_x: 12, position_y: -5, buttons: 0, ..Default::default() });

        // Closing the F1 menu resumes cleanly from the preserved position with no jump.
        let resumed = apply_mouse_sample(&mut mouse, (3, 4), 0b10, false);
        assert_eq!(resumed, MouseState { position_x: 15, position_y: -1, buttons: 0b10, ..Default::default() });
    }

    #[test]
    fn pads_connect_report_and_disconnect() {
        let (hub, host) = fake();
        let log = Log::default();
        register(hub, GAMEPAD_KIND, 2, &log);
        // Blocking enumeration ran before registration returned: with no
        // host pad the keyboard's stand-in is the only one.
        assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);

        host.lock().unwrap().pads[1] = Some(PadState {
            buttons: A,
            left_x: 0.5,
            ..Default::default()
        });
        hub.poll();
        assert_eq!(
            log.lock().unwrap()[1..],
            [(1, STATUS_CONNECTED, 0), (FALLBACK, 0, STATUS_CONNECTED)]
        );

        let first = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(pad(first).buttons, A);
        assert_eq!(pad(first).left_x, 0.5);
        // No change, no new reading.
        hub.poll();
        let again = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(again, first);
        release(again);

        std::thread::sleep(Duration::from_millis(2));
        host.lock().unwrap().pads[1].as_mut().unwrap().buttons = B;
        hub.poll();
        let second = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(pad(second).buttons, B);
        let (t1, s1) = stamp(first);
        let (t2, s2) = stamp(second);
        assert!(t2 > t1 && s2 == s1 + 1);
        assert!(t2 <= now());

        // The title's edge check: previous of current, and back again.
        assert_eq!(walk(hub, 0x30, second), Ok(first));
        assert_eq!(walk(hub, 0x28, first), Ok(second));
        assert_eq!(walk(hub, 0x28, second), Err(READING_NOT_FOUND));
        assert_eq!(walk(hub, 0x30, first), Err(READING_NOT_FOUND));
        for r in [first, first, second, second] {
            release(r);
        }

        host.lock().unwrap().pads[1] = None;
        hub.poll();
        assert_eq!(
            log.lock().unwrap()[3..],
            [(1, 0, STATUS_CONNECTED), (FALLBACK, STATUS_CONNECTED, 0)]
        );
        assert_eq!(current(hub, GAMEPAD_KIND, 1), Err(DEVICE_DISCONNECTED));
        // The stand-in is back, at rest.
        let rest = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(rest), PadState::default());
        release(rest);
    }

    #[test]
    fn keys_feed_the_keyboard_and_the_stand_in_pad() {
        let (hub, host) = fake();
        let log = Log::default();
        register(hub, KEYBOARD_KIND, 2, &log);
        assert_eq!(*log.lock().unwrap(), [(KEYBOARD, STATUS_CONNECTED, 0)]);

        let keys = vec![key(b'W'), key(0x0D), key(b'L'), key(b'C')];
        host.lock().unwrap().keys = keys.clone();
        hub.poll();
        let r = current(hub, KEYBOARD_KIND, KEYBOARD).unwrap();
        let count = slot::<extern "system" fn(*const Reading) -> u32, _>(r, 0x70);
        let state =
            slot::<extern "system" fn(*const Reading, u32, *mut KeyState) -> u32, _>(r, 0x78);
        assert_eq!(count(r), 4);
        let mut got = [KeyState::default(); 8];
        assert_eq!(state(r, 8, got.as_mut_ptr()), 4);
        assert_eq!(got[..4], keys[..]);
        release(r);

        let r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(
            pad(r),
            PadState {
                buttons: A,
                left_y: 1.0,
                right_x: 1.0,
                right_trigger: 1.0,
                ..Default::default()
            }
        );
        release(r);
        // A keyboard reading is no gamepad reading.
        assert_eq!(current(hub, GAMEPAD_KIND, KEYBOARD), Err(READING_NOT_FOUND));
    }

    #[test]
    fn the_stand_in_pad_reads_letters_by_their_place() {
        // An AZERTY keyboard: the key above S is marked Z, the one left of S is Q.
        let at = |scan_code, virtual_key| KeyState { scan_code, virtual_key, ..Default::default() };
        let pad = fallback(&[at(0x11, b'Z'), at(0x1E, b'Q')]);
        assert_eq!((pad.left_x, pad.left_y, pad.left_trigger), (-1.0, 1.0, 0.0));
        // Its key marked W is in the bottom row, where the left trigger is; the one marked A is
        // the left shoulder's.
        let pad = fallback(&[at(0x2C, b'W'), at(0x10, b'A')]);
        assert_eq!((pad.left_x, pad.left_y, pad.left_trigger), (0.0, 0.0, 1.0));
        assert_eq!(pad.buttons, LEFT_SHOULDER);
        // A letter in none of the pad's places presses nothing (Dvorak's S, right of L).
        assert_eq!(fallback(&[at(0x27, b'S')]), PadState::default());
        // Keys that are no letters are the same on every layout.
        assert_eq!(fallback(&[at(0x1C, 0x0D)]).buttons, A);
    }

    #[test]
    fn a_host_pad_feeds_the_one_pad_which_never_goes() {
        let (hub, host) = fake_with(true);
        let log = Log::default();
        register(hub, GAMEPAD_KIND, 2, &log);
        assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);
        let pad = |hub: &Hub| match &hub.slots_read()[FALLBACK].history.back().unwrap().value {
            Value::Pad(p) => *p,
            _ => unreachable!(),
        };
        host.lock().unwrap().keys = vec![key(b'D')];
        hub.poll();
        assert_eq!(pad(hub).left_x, 1.0);
        // A pad is switched on, in any slot: its input arrives, beside the
        // keyboard's, and no device comes or goes.
        host.lock().unwrap().pads[2] = Some(PadState { buttons: A, left_y: -0.5, ..Default::default() });
        hub.poll();
        let p = pad(hub);
        assert_eq!((p.buttons, p.left_x, p.left_y), (A, 1.0, -0.5));
        let device: *const Device = &hub.devices[FALLBACK];
        set_rumble(device, &[1.0, 0.0, 0.0, 0.0]);
        hub.poll();
        assert_eq!(host.lock().unwrap().rumble, [(2, u16::MAX, 0)]);
        // And off again.
        host.lock().unwrap().pads[2] = None;
        host.lock().unwrap().keys.clear();
        hub.poll();
        assert_eq!(pad(hub), PadState::default());
        assert_eq!(log.lock().unwrap().len(), 1);
        assert!(!hub.slots_read()[2].connected);
    }

    #[test]
    fn async_enumeration_waits_for_the_poll_and_unregistering_stops_callbacks() {
        let (hub, host) = fake();
        let log = Log::default();
        let token = register(hub, GAMEPAD_KIND, ASYNC_ENUMERATION, &log);
        assert!(log.lock().unwrap().is_empty());
        hub.poll();
        assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);

        let unregister = slot::<extern "system" fn(This, u64, u64) -> bool, _>(&hub.object, 0x68);
        assert!(unregister(&hub.object, token, 5000));
        host.lock().unwrap().pads[0] = Some(PadState::default());
        hub.poll();
        assert_eq!(log.lock().unwrap().len(), 1);
    }

    #[test]
    fn unregistering_waits_for_a_running_callback() {
        use std::sync::atomic::AtomicBool;
        static INSIDE: AtomicBool = AtomicBool::new(false);
        static LEAVE: AtomicBool = AtomicBool::new(false);
        static FROM_INSIDE: AtomicU32 = AtomicU32::new(0);
        extern "system" fn slow(
            token: u64,
            context: *mut c_void,
            _: *const Device,
            _: u64,
            _: u32,
            _: u32,
        ) {
            // From inside its own callback, unregistering fails at once.
            let unregister = slot::<extern "system" fn(This, u64, u64) -> bool, _>(context, 0x68);
            if !unregister(context.cast(), token, 0) {
                FROM_INSIDE.fetch_add(1, Ordering::SeqCst);
            }
            INSIDE.store(true, Ordering::SeqCst);
            while !LEAVE.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        let (hub, host) = fake();
        type Register = extern "system" fn(
            This,
            *const Device,
            u32,
            u32,
            u32,
            *mut c_void,
            Option<DeviceCallback>,
            *mut u64,
        ) -> HRESULT;
        let register = slot::<Register, _>(&hub.object, 0x48);
        let mut token = 0;
        let context = (&raw const hub.object).cast_mut().cast();
        assert_eq!(
            register(&hub.object, std::ptr::null(), GAMEPAD_KIND, 1, 0, context, Some(slow), &mut token),
            S_OK
        );
        host.lock().unwrap().pads[1] = Some(PadState::default());
        let poller = std::thread::spawn(|| hub.poll());
        while !INSIDE.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(1));
        }
        let unregister = slot::<extern "system" fn(This, u64, u64) -> bool, _>(&hub.object, 0x68);
        assert!(!unregister(&hub.object, token, 5000), "times out while it runs");
        let leave = std::thread::spawn(|| {
            std::thread::sleep(Duration::from_millis(50));
            LEAVE.store(true, Ordering::SeqCst);
        });
        let start = Instant::now();
        assert!(unregister(&hub.object, token, u64::MAX), "waits for it");
        assert!(start.elapsed() >= Duration::from_millis(40));
        assert_eq!(FROM_INSIDE.load(Ordering::SeqCst), 1);
        poller.join().unwrap();
        leave.join().unwrap();
    }

    #[test]
    fn devices_are_found_by_id_and_rumble_reaches_the_host() {
        let (hub, host) = fake();
        host.lock().unwrap().pads[2] = Some(PadState::default());
        hub.poll();
        let device = &hub.devices[2] as *const Device;
        let info = slot::<extern "system" fn(*const Device) -> *const u8, _>(device, 0x18);
        // SAFETY: the info has the id at +0x20.
        let id = unsafe { *(info(device).add(0x20) as *const [u8; 32]) };
        assert_ne!(id, [0; 32]);

        type Find = extern "system" fn(This, *const [u8; 32], Out) -> HRESULT;
        let find = slot::<Find, _>(&hub.object, 0x80);
        let mut out = std::ptr::null();
        assert_eq!(find(&hub.object, &id, &mut out), S_OK);
        assert_eq!(out, device.cast());
        assert_eq!(find(&hub.object, &[1; 32], &mut out), DEVICE_NOT_FOUND);
        assert!(out.is_null());

        type Rumble = extern "system" fn(*const Device, *const [f32; 4]);
        let rumble = slot::<Rumble, _>(device, 0x50);
        rumble(device, &[0.5, 1.0, 1.0, 1.0]);
        rumble(&hub.devices[FALLBACK], &[1.0; 4]);
        hub.poll();
        // Repeating the same rumble values must not send a redundant host write.
        rumble(device, &[0.5, 1.0, 1.0, 1.0]);
        hub.poll();
        rumble(device, std::ptr::null());
        hub.poll();
        assert_eq!(host.lock().unwrap().rumble, [(2, 32767, 65535), (2, 0, 0)]);
    }
}
