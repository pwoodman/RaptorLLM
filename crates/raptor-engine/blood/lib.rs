//! One Blood runtime shared by the model reader, tokenizer and inference engine.
#![cfg(feature = "native")]

unsafe extern "C" {
    fn blood_last_trap_code() -> i32;
}

// A zero return on trap must never be mistaken for a valid token or width.
pub fn checked<T>(value: T) -> T {
    check_trap();
    value
}

pub fn check_trap() {
    assert_eq!(
        unsafe { blood_last_trap_code() },
        0,
        concat!("Blood decode trapped in raptor-blood-sha256=", env!("RAPTOR_BLOOD_SHA256"))
    );
}
