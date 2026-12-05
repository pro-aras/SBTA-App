#![forbid(unsafe_code)]

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=assets/sbta-logo.ico");

    #[cfg(target_os = "windows")]
    {
        if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
            let mut res = winresource::WindowsResource::new();
            res.set_icon("assets/sbta-logo.ico");
            res.set("ProductName", "SBTA");
            res.set("FileDescription", "SBTA Halal Spot Crypto Desktop Manager");
            res.set("CompanyName", "Pro-Aras");
            res.set("OriginalFilename", "sbta-live.exe");
            res.set("InternalName", "sbta-live");
            if let Err(err) = res.compile_for("sbta-live") {
                panic!("failed compiling Windows executable icon/version resources: {err}");
            }
        }
    }
}
