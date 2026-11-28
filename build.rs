use std::{env, path::Path, process::Command};

fn git(root: &Path, args: &[&str]) -> Option<String> {
    let output = Command::new("git")
        .arg("-C")
        .arg(root)
        .args(args)
        .output()
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

fn provenance(root: &Path, prefix: &str) {
    let commit = git(root, &["rev-parse", "HEAD"]).unwrap_or_else(|| "unknown".into());
    let dirty = git(root, &["status", "--porcelain", "--untracked-files=all"])
        .is_none_or(|status| !status.is_empty());
    println!("cargo:rustc-env=MEGADATA_{prefix}_COMMIT={commit}");
    println!("cargo:rustc-env=MEGADATA_{prefix}_DIRTY={dirty}");
    if let Some(files) = git(
        root,
        &["ls-files", "--cached", "--others", "--exclude-standard"],
    ) {
        for file in files.lines() {
            println!("cargo:rerun-if-changed={}", root.join(file).display());
        }
    }
    for directory in ["src", "python"] {
        let path = root.join(directory);
        if path.exists() {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
    if let Some(git_dir) = git(root, &["rev-parse", "--absolute-git-dir"]) {
        println!("cargo:rerun-if-changed={git_dir}/HEAD");
        println!("cargo:rerun-if-changed={git_dir}/index");
        println!("cargo:rerun-if-changed={git_dir}/refs");
        println!("cargo:rerun-if-changed={git_dir}/packed-refs");
    }
}

fn main() {
    // Git dirtiness can change without tracked source mtimes changing.
    println!("cargo:rerun-if-changed=.megadata-provenance-always-recheck");
    let root = env::var_os("CARGO_MANIFEST_DIR").expect("Cargo manifest directory");
    let root = Path::new(&root);
    provenance(root, "SOURCE");
    // 公开仓库从 crates.io 获取 bbpe_rs，不存在可核验的兄弟仓库 commit。
    println!("cargo:rustc-env=MEGADATA_BBPE_SOURCE=crates.io");
}
