fn main() {
    println!("cargo:rustc-link-arg-cdylib=/DELAYLOAD:portside-probe-delayed.dll");
    println!("cargo:rustc-link-lib=delayimp");
}
