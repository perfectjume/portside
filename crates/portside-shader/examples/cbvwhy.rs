//! cbvwhy <dir>: translate every saved container (`.cdxil`) and count why
//! constant-buffer reads from tables got no `USER_TABLE_CBV` word (diagnostics).
fn main() {
    let dir = std::env::args().nth(1).expect("dir");
    let (mut ok, mut failed) = (0, 0);
    for e in std::fs::read_dir(&dir).unwrap().flatten() {
        let p = e.path();
        if p.extension().is_none_or(|x| x != "cdxil") {
            continue;
        }
        let bytes = std::fs::read(&p).unwrap();
        match portside_shader::emit::translate(&bytes) {
            Ok(_) => ok += 1,
            Err(_) => failed += 1,
        }
    }
    let why = portside_shader::emit::TABLE_CBV_WHY.each_ref().map(|c| c.load(std::sync::atomic::Ordering::Relaxed));
    println!("translated {ok}, failed {failed}");
    println!("word {} | dynamic base {} | per lane {} | register offset {} | not an entry {} | no room {} | picked {}", why[0], why[1], why[2], why[3], why[4], why[5], why[6]);
}
