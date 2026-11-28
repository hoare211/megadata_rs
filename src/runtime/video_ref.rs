//! A6：跨进程视频引用协议（v1）。
//!
//! 公开使用说明见 `docs/guide/使用指南.md` §4.10。
//!
//! 引用头由产生进程写入 batch（`_video_ref`），每条 video 条目通过
//! `video_ref` 指向同一对象。接收进程按 `dataset + shard + generation`
//! 重新定位并校验，不信任进程内 `store_id`（它只在产生进程内有意义）。
//!
//! 关键约束：
//! - 冻结布局不变：本模块只读 `col_vid_blob`，不改 `vid_rec`/blob 字节。
//! - 校验先于分配：版本/身份/代际/长度/区间全部通过后才 `vec![0; len]`。
//! - 读取无状态：每次按身份重新定位；句柄缓存只影响性能，淘汰不影响正确性。

use crate::builder::metadata::DatasetManifest;
use crate::io::CloudIoManager;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{File, Metadata};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::SystemTime;

/// 协议版本（只接受 1）。
pub const VIDEO_REF_VERSION: u32 = 1;

/// 有界句柄缓存容量（每个进程）。
const HANDLE_CACHE_CAPACITY: usize = 8;

/// 批次内共享的视频引用头。
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct VideoRefHeader {
    /// 协议版本。
    pub v: u32,
    /// 数据集身份：规范化 manifest JSON 的 sha256。
    #[serde(rename = "dataset")]
    pub dataset_id: String,
    /// 定位提示（manifest 路径/URL），不是身份。
    pub index: String,
    /// 主 shard 文件名（sidecar 由后缀派生）。
    pub shard: String,
    /// `col_vid_blob` 内容代际（manifest 的 sha256:col_vid_blob）。
    pub generation: String,
    /// 该代际 blob 的字节长度。
    pub blob_len: u64,
    /// 产生进程 id（同进程才走 store_id 快速路径）。
    pub pid: u32,
}

impl VideoRefHeader {
    /// 当前进程 id（构造引用头时使用）。
    pub fn current_pid() -> u32 {
        std::process::id()
    }
}

/// 数据集身份：规范化 manifest JSON 的 sha256。
///
/// `DatasetManifest` 内部的 map 均为 `BTreeMap`/有序结构（见 metadata.rs），
/// `serde_json` 序列化顺序稳定；同一二进制、同一 manifest 必然得到同一 id。
pub fn dataset_id_of(manifest: &DatasetManifest) -> std::io::Result<String> {
    let bytes = serde_json::to_vec(manifest)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
    Ok(hex::encode(Sha256::digest(&bytes)))
}

struct CachedManifest {
    dataset_id: String,
    manifest: DatasetManifest,
    stamp: Option<FileStamp>,
}

/// Published sidecars are immutable. Detect ordinary in-place writes (including restored
/// mtime) and replacement; privileged writers able to forge filesystem metadata are out of scope.
#[derive(Clone, Debug, PartialEq, Eq)]
struct FileStamp {
    len: u64,
    modified: Option<SystemTime>,
    #[cfg(unix)]
    identity: (u64, u64, i64, i64),
}

fn file_stamp(meta: &Metadata) -> FileStamp {
    #[cfg(unix)]
    use std::os::unix::fs::MetadataExt;
    FileStamp {
        len: meta.len(),
        modified: meta.modified().ok(),
        #[cfg(unix)]
        identity: (meta.dev(), meta.ino(), meta.ctime(), meta.ctime_nsec()),
    }
}

struct CachedFile {
    file: File,
    blob_len: u64,
    last_used: u64,
    /// 校验过的 fd 与路径必须仍指向同一不可变发布对象。
    path: PathBuf,
    stamp: FileStamp,
}

#[derive(Default)]
struct HandleCache {
    files: HashMap<String, CachedFile>,
    clock: u64,
}

/// manifest 缓存：`index`（路径/URL）→ 解析结果 + 身份。
static MANIFESTS: OnceLock<Mutex<HashMap<String, Arc<CachedManifest>>>> = OnceLock::new();
/// 有界句柄缓存：`dataset\0shard\0generation` → 已打开文件。
static HANDLES: OnceLock<Mutex<HandleCache>> = OnceLock::new();
static CLOUD_IO: OnceLock<CloudIoManager> = OnceLock::new();

fn cloud_io() -> &'static CloudIoManager {
    CLOUD_IO.get_or_init(CloudIoManager::new)
}

fn runtime() -> &'static tokio::runtime::Runtime {
    static RT: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
    RT.get_or_init(|| {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("failed to build tokio runtime for video ref resolver")
    })
}

#[cfg(test)]
thread_local! {
    static AFTER_MANIFEST_READ: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
        std::cell::RefCell::new(None);
}

fn load_local_manifest(index: &str) -> std::io::Result<(DatasetManifest, FileStamp)> {
    let file = File::open(index)?;
    let stamp = file_stamp(&file.metadata()?);
    let manifest: DatasetManifest = serde_json::from_reader(std::io::BufReader::new(&file))?;
    manifest.validate()?;
    #[cfg(test)]
    AFTER_MANIFEST_READ.with(|hook| {
        if let Some(hook) = hook.borrow_mut().take() {
            hook();
        }
    });
    if file_stamp(&file.metadata()?) != stamp || file_stamp(&std::fs::metadata(index)?) != stamp {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "video manifest changed during read; re-read the batch",
        ));
    }
    Ok((manifest, stamp))
}

fn manifest_for(index: &str, expected: &str) -> std::io::Result<Arc<CachedManifest>> {
    if index.starts_with("http://")
        || index.starts_with("https://")
        || index.starts_with("s3://")
        || index.starts_with("gs://")
    {
        // No local stamp can prove a remote URL fresh. load_smart performs a new
        // GET (not a sidecar-cache lookup); never retain or reuse remote manifests.
        let manifest = DatasetManifest::load_smart(runtime(), index)?;
        return Ok(Arc::new(CachedManifest {
            dataset_id: dataset_id_of(&manifest)?,
            manifest,
            stamp: None,
        }));
    }
    let cache = MANIFESTS.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(entry) = cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(index)
        .cloned()
    {
        let stamp = std::fs::metadata(index).ok().map(|m| file_stamp(&m));
        if stamp.is_some() && entry.dataset_id == expected && entry.stamp == stamp {
            return Ok(entry);
        }
    }
    // Parse and validate outside the cache lock, binding content to the same fd.
    let (manifest, stamp) = load_local_manifest(index)?;
    let dataset_id = dataset_id_of(&manifest)?;
    let entry = Arc::new(CachedManifest {
        dataset_id,
        manifest,
        stamp: Some(stamp),
    });
    let mut entries = cache.lock().unwrap_or_else(|e| e.into_inner());
    if entries.len() >= HANDLE_CACHE_CAPACITY
        && !entries.contains_key(index)
        && let Some(victim) = entries.keys().next().cloned()
    {
        entries.remove(&victim);
    }
    entries.insert(index.to_string(), entry.clone());
    Ok(entry)
}

fn base_dir_of(index: &str) -> String {
    let remote = index.starts_with("http://")
        || index.starts_with("https://")
        || index.starts_with("s3://")
        || index.starts_with("gs://");
    if remote {
        index
            .rsplit_once('/')
            .map(|(base, _)| base.to_string())
            .unwrap_or_else(|| ".".to_string())
    } else {
        Path::new(index)
            .parent()
            .map(|p| p.to_string_lossy().to_string())
            .unwrap_or_else(|| ".".to_string())
    }
}

fn sidecar_filename(shard_filename: &str, ext: &str) -> String {
    Path::new(shard_filename)
        .with_extension(ext)
        .to_string_lossy()
        .to_string()
}

fn handle_key(index: &str, dataset: &str, shard: &str, generation: &str) -> String {
    format!("{index}\u{0}{dataset}\u{0}{shard}\u{0}{generation}")
}

fn cache_key_tail(dataset: &str, shard: &str) -> String {
    let head: String = dataset.chars().take(12).collect();
    format!("dataset={head}… shard={shard}")
}

/// Hash the actual read fd using bounded positional reads, never reopen its path.
fn verify_generation(file: &File, meta: &Metadata, generation: &str) -> std::io::Result<()> {
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut offset = 0;
    while offset < meta.len() {
        let n = (meta.len() - offset).min(buf.len() as u64) as usize;
        crate::runtime::video_blob::pread_exact(file, &mut buf[..n], offset)?;
        hasher.update(&buf[..n]);
        offset += n as u64;
    }
    let actual = hex::encode(hasher.finalize());
    if actual != generation {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "video sidecar generation mismatch: expected sha256={generation}, got {actual} \
                 — the dataset or cache was replaced/updated between processes; re-read the batch"
            ),
        ));
    }
    if file_stamp(&file.metadata()?) != file_stamp(meta) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "video sidecar generation changed during verification",
        ));
    }
    Ok(())
}

/// 定位并按代际校验 `col_vid_blob`，返回缓存句柄的 clone 与实际长度。
fn open_verified_blob(
    index: &str,
    shard: &str,
    generation: &str,
    claimed_len: u64,
) -> std::io::Result<(File, u64, PathBuf, FileStamp)> {
    let base = base_dir_of(index);
    let filename = sidecar_filename(shard, "col_vid_blob");
    let path = cloud_io()
        .ensure_local_file_verified_for_video(runtime(), &base, &filename, Some(generation))
        .map_err(|e| {
            std::io::Error::new(
                e.kind(),
                format!(
                    "failed to locate video sidecar {filename} for shard {shard} \
                     (generation {generation}): {e}"
                ),
            )
        })?;
    let file = File::open(&path)?;
    let meta = file.metadata()?;
    if meta.len() != claimed_len {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "video sidecar {filename} length {} does not match reference blob_len {claimed_len} \
                 — stale or replaced dataset",
                meta.len()
            ),
        ));
    }
    verify_generation(&file, &meta, generation)?;
    Ok((file, meta.len(), PathBuf::from(path), file_stamp(&meta)))
}

fn cached_file(
    key: &str,
    index: &str,
    shard: &str,
    generation: &str,
    claimed_len: u64,
) -> std::io::Result<(File, u64, FileStamp)> {
    let cache = HANDLES.get_or_init(|| Mutex::new(HandleCache::default()));
    {
        let mut state = cache.lock().unwrap_or_else(|e| e.into_inner());
        state.clock = state.clock.wrapping_add(1);
        let now = state.clock;
        if let Some(entry) = state.files.get_mut(key) {
            let fresh = entry
                .file
                .metadata()
                .map(|m| file_stamp(&m) == entry.stamp)
                .unwrap_or(false)
                && std::fs::metadata(&entry.path)
                    .map(|m| file_stamp(&m) == entry.stamp)
                    .unwrap_or(false);
            if fresh {
                if claimed_len != entry.blob_len {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "video sidecar length does not match reference blob_len",
                    ));
                }
                match entry.file.try_clone() {
                    Ok(file) => {
                        entry.last_used = now;
                        return Ok((file, entry.blob_len, entry.stamp.clone()));
                    }
                    Err(_) => {
                        state.files.remove(key);
                    }
                }
            } else {
                // 文件被替换/截断：丢弃缓存，重开并重新校验代际。
                state.files.remove(key);
            }
        }
    }
    // 解析/校验在锁外（远端可能下载，不能阻塞其它读）。
    let (file, blob_len, path, stamp) = open_verified_blob(index, shard, generation, claimed_len)?;
    let clone = file.try_clone()?;
    let mut state = cache.lock().unwrap_or_else(|e| e.into_inner());
    if state.files.len() >= HANDLE_CACHE_CAPACITY
        && let Some(victim) = state
            .files
            .iter()
            .min_by_key(|(_, v)| v.last_used)
            .map(|(k, _)| k.clone())
    {
        state.files.remove(&victim);
    }
    state.clock = state.clock.wrapping_add(1);
    let last_used = state.clock;
    state.files.insert(
        key.to_string(),
        CachedFile {
            file,
            blob_len,
            last_used,
            path,
            stamp: stamp.clone(),
        },
    );
    Ok((clone, blob_len, stamp))
}

/// 按引用头读取 `[offset, offset+len)`。
///
/// 校验顺序固定：版本 → 数据集身份 → shard → 代际 → 文件长度 → 区间，
/// 全部通过后才分配缓冲（与 `VideoBlobStore::read` 同纪律）。
pub fn read_video_ref(header: &VideoRefHeader, offset: u64, len: u64) -> std::io::Result<Vec<u8>> {
    read_video_ref_with_budget(
        header,
        offset,
        len,
        crate::runtime::video_blob::VideoBlobStore::global(),
    )
}

fn read_video_ref_with_budget(
    header: &VideoRefHeader,
    offset: u64,
    len: u64,
    budget: &crate::runtime::video_blob::VideoBlobStore,
) -> std::io::Result<Vec<u8>> {
    let context = cache_key_tail(&header.dataset_id, &header.shard);
    if header.v != VIDEO_REF_VERSION {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "unsupported video reference version {} (this build supports v{VIDEO_REF_VERSION}); {context}",
                header.v
            ),
        ));
    }
    // 零长占位记录：无字节可读，也无需定位文件。
    if len == 0 {
        return Ok(Vec::new());
    }
    let entry = manifest_for(&header.index, &header.dataset_id)?;
    if entry.dataset_id != header.dataset_id {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "video reference dataset mismatch: header={} manifest={} for {}; the batch was \
                 produced from a different dataset version",
                header.dataset_id, entry.dataset_id, header.index
            ),
        ));
    }
    let shard = entry
        .manifest
        .shards
        .iter()
        .find(|s| s.filename == header.shard)
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "video reference shard {} not found in manifest {} ({context})",
                    header.shard, header.index
                ),
            )
        })?;
    let generation = shard.hashes.get("sha256:col_vid_blob").ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "video reference shard {} has no sha256:col_vid_blob in the manifest ({context})",
                header.shard
            ),
        )
    })?;
    if generation != &header.generation {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "video reference generation mismatch for shard {}: header={} manifest={generation} \
                 — the dataset was rebuilt; re-read the batch ({context})",
                header.shard, header.generation
            ),
        ));
    }

    let key = handle_key(
        &header.index,
        &header.dataset_id,
        &header.shard,
        &header.generation,
    );
    let (file, blob_len, stamp) = cached_file(
        &key,
        &header.index,
        &header.shard,
        &header.generation,
        header.blob_len,
    )?;
    let end = offset.checked_add(len).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("video reference range offset={offset} len={len} overflows u64 ({context})"),
        )
    })?;
    if end > blob_len {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!(
                "video reference range [{offset}, {end}) beyond col_vid_blob length {blob_len} \
                 ({context}) — blob/rec inconsistent"
            ),
        ));
    }
    let size = usize::try_from(len).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "video reference length exceeds address space",
        )
    })?;
    let _reservation = budget.reserve_ondemand(len);
    let mut buf = vec![0u8; size];
    crate::runtime::video_blob::pread_exact(&file, &mut buf, offset)?;
    if file_stamp(&file.metadata()?) != stamp {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "video sidecar generation changed during read",
        ));
    }
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::metadata::{GlobalStats, ShardMeta};
    use std::collections::BTreeMap;

    fn make_manifest(dir: &Path, blob: &[u8], shard: &str) -> DatasetManifest {
        use crate::builder::metadata::StorageFormat;

        let mut hashes = BTreeMap::new();
        hashes.insert(
            "sha256:col_vid_blob".to_string(),
            hex::encode(Sha256::digest(blob)),
        );
        std::fs::write(dir.join(sidecar_filename(shard, "col_vid_blob")), blob).unwrap();
        let mut manifest = DatasetManifest::new(StorageFormat::Memmap, 8);
        manifest.shards = vec![ShardMeta {
            shard_id: 0,
            filename: shard.to_string(),
            num_batches: 1,
            size_bytes: 0,
            hashes,
            align_aud_range: None,
        }];
        manifest.global_stats = GlobalStats {
            total_batches: 1,
            total_shards: 1,
            ..Default::default()
        };
        manifest
    }

    fn write_manifest(dir: &Path, manifest: &DatasetManifest) -> String {
        let path = dir.join("index.json");
        std::fs::write(&path, serde_json::to_vec(manifest).unwrap()).unwrap();
        path.to_string_lossy().to_string()
    }

    fn header_for(
        index: &str,
        manifest: &DatasetManifest,
        shard: &str,
        blob_len: u64,
    ) -> VideoRefHeader {
        VideoRefHeader {
            v: VIDEO_REF_VERSION,
            dataset_id: dataset_id_of(manifest).unwrap(),
            index: index.to_string(),
            shard: shard.to_string(),
            generation: manifest.shards[0].hashes["sha256:col_vid_blob"].clone(),
            blob_len,
            pid: u32::MAX, // 测试里强制走引用路径
        }
    }

    fn tmp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "megadata_vidref_{}_{}_{tag}",
            std::process::id(),
            std::thread::current()
                .name()
                .unwrap_or("t")
                .replace("::", "_")
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn reference_read_roundtrip_and_bounds() {
        let dir = tmp_dir("roundtrip");
        let blob: Vec<u8> = (0..=255u8).cycle().take(4096).collect();
        let manifest = make_manifest(&dir, &blob, "shard_00000.bin");
        let index = write_manifest(&dir, &manifest);
        let header = header_for(&index, &manifest, "shard_00000.bin", blob.len() as u64);

        assert_eq!(read_video_ref(&header, 10, 32).unwrap(), blob[10..42]);
        assert!(read_video_ref(&header, 4090, 16).is_err(), "越界必须失败");
        assert!(
            read_video_ref(&header, u64::MAX, 1).is_err(),
            "溢出必须失败"
        );
        assert!(read_video_ref(&header, 0, 0).unwrap().is_empty());
    }

    #[test]
    fn reference_rejects_dataset_generation_and_shard_mismatch() {
        let dir = tmp_dir("mismatch");
        let blob = vec![7u8; 256];
        let manifest = make_manifest(&dir, &blob, "shard_00000.bin");
        let index = write_manifest(&dir, &manifest);
        let mut header = header_for(&index, &manifest, "shard_00000.bin", blob.len() as u64);

        header.dataset_id = "0".repeat(64);
        assert!(
            read_video_ref(&header, 0, 1).is_err(),
            "dataset 不符必须失败"
        );

        let mut header = header_for(&index, &manifest, "shard_00000.bin", blob.len() as u64);
        header.generation = "0".repeat(64);
        assert!(
            read_video_ref(&header, 0, 1).is_err(),
            "generation 不符必须失败"
        );

        let mut header = header_for(&index, &manifest, "shard_00000.bin", blob.len() as u64);
        header.shard = "shard_99999.bin".to_string();
        assert!(
            read_video_ref(&header, 0, 1).is_err(),
            "shard 不在 manifest 必须失败"
        );

        let mut header = header_for(&index, &manifest, "shard_00000.bin", blob.len() as u64);
        header.blob_len += 1;
        assert!(read_video_ref(&header, 0, 1).is_err(), "长度不符必须失败");
    }

    #[test]
    fn handle_cache_is_bounded_and_eviction_is_transparent() {
        use crate::builder::metadata::StorageFormat;

        let dir = tmp_dir("cachebound");
        let mut manifest = DatasetManifest::new(StorageFormat::Memmap, 8);
        let mut shards = Vec::new();
        for i in 0..12usize {
            let name = format!("shard_{i:05}.bin");
            let blob = vec![i as u8; 64];
            std::fs::write(dir.join(sidecar_filename(&name, "col_vid_blob")), &blob).unwrap();
            let mut hashes = BTreeMap::new();
            hashes.insert(
                "sha256:col_vid_blob".to_string(),
                hex::encode(Sha256::digest(&blob)),
            );
            shards.push(ShardMeta {
                shard_id: i,
                filename: name,
                num_batches: 1,
                size_bytes: 0,
                hashes,
                align_aud_range: None,
            });
        }
        manifest.shards = shards;
        manifest.global_stats = GlobalStats {
            total_batches: 12,
            total_shards: 12,
            ..Default::default()
        };
        let index = write_manifest(&dir, &manifest);

        for i in 0..12usize {
            let shard = format!("shard_{i:05}.bin");
            let mut header = header_for(&index, &manifest, &shard, 64);
            header.generation = manifest.shards[i].hashes["sha256:col_vid_blob"].clone();
            // 缓存容量 8 < 12 个 shard：淘汰后重开必须仍能读到正确字节。
            assert_eq!(
                read_video_ref(&header, 0, 8).unwrap(),
                vec![i as u8; 8],
                "第 {i} 个 shard 淘汰重开后读错"
            );
        }
        let len = HANDLES
            .get()
            .map(|c| c.lock().unwrap().files.len())
            .unwrap_or(0);
        assert!(
            len <= HANDLE_CACHE_CAPACITY,
            "句柄缓存应有界（{len} > {HANDLE_CACHE_CAPACITY}）"
        );
    }

    /// B2：屏障对齐的并发读——同一引用头多线程读取不得串读/错读。
    #[test]
    fn concurrent_reference_reads_are_consistent() {
        use std::sync::{Arc as StdArc, Barrier};

        let dir = tmp_dir("concurrent");
        let mut blob = vec![0u8; 64 * 64];
        for block in 0..64usize {
            for i in 0..64usize {
                blob[block * 64 + i] = (block as u8) ^ (i as u8);
            }
        }
        let manifest = make_manifest(&dir, &blob, "shard_00000.bin");
        let index = write_manifest(&dir, &manifest);
        let header = StdArc::new(header_for(
            &index,
            &manifest,
            "shard_00000.bin",
            blob.len() as u64,
        ));
        let barrier = StdArc::new(Barrier::new(8));
        let mut handles = Vec::new();
        for t in 0..8usize {
            let header = header.clone();
            let barrier = barrier.clone();
            let expected = blob.clone();
            handles.push(std::thread::spawn(move || {
                barrier.wait(); // 确定性同时起跑（不用 sleep）
                for k in 0..50usize {
                    let block = (t * 7 + k * 13) % 64;
                    let offset = block * 64;
                    let len = 1 + (k % 64);
                    if offset + len > expected.len() {
                        continue;
                    }
                    let got = read_video_ref(&header, offset as u64, len as u64).unwrap();
                    assert_eq!(
                        got,
                        expected[offset..offset + len],
                        "并发引用读错：thread={t} offset={offset} len={len}"
                    );
                }
            }));
        }
        for h in handles {
            h.join().expect("worker panicked");
        }
    }

    #[test]
    fn reference_and_local_reads_share_reservation_budget() {
        use crate::runtime::video_blob::VideoBlobStore;
        use std::sync::{Arc, Barrier, mpsc};
        use std::time::Duration;
        let dir = tmp_dir("budget");
        let manifest = make_manifest(&dir, &[1; 64], "shard.bin");
        let index = write_manifest(&dir, &manifest);
        let header = header_for(&index, &manifest, "shard.bin", 64);
        read_video_ref(&header, 0, 8).unwrap();
        let budget = Arc::new(VideoBlobStore::new_empty());
        budget.set_ondemand_limit(8);
        let id = budget.register(File::open(dir.join("shard.col_vid_blob")).unwrap(), 64);
        let held = budget.reserve_ondemand(8);
        let barrier = Arc::new(Barrier::new(3));
        let (tx, rx) = mpsc::channel();
        std::thread::scope(|scope| {
            for reference in [true, false] {
                let budget = budget.clone();
                let barrier = barrier.clone();
                let tx = tx.clone();
                let header = &header;
                scope.spawn(move || {
                    barrier.wait();
                    let result = if reference {
                        read_video_ref_with_budget(header, 0, 8, &budget)
                    } else {
                        budget.read_tracked(id, 0, 8)
                    };
                    tx.send(result.unwrap()).unwrap();
                });
            }
            barrier.wait();
            assert!(
                rx.recv_timeout(Duration::from_millis(100)).is_err(),
                "both read paths must wait for the held reservation"
            );
            assert_eq!(budget.in_flight_bytes(), 8);
            drop(held);
            assert_eq!(rx.recv_timeout(Duration::from_secs(5)).unwrap(), vec![1; 8]);
            assert_eq!(rx.recv_timeout(Duration::from_secs(5)).unwrap(), vec![1; 8]);
        });
        assert_eq!(budget.in_flight_bytes(), 0);
        assert!(budget.read_tracked(u64::MAX, 0, 8).is_err());
        assert_eq!(budget.in_flight_bytes(), 0);
    }

    #[test]
    fn hot_reference_rejects_bad_length() {
        let dir = tmp_dir("hotlength");
        let manifest = make_manifest(&dir, &[1; 64], "shard.bin");
        let index = write_manifest(&dir, &manifest);
        let mut header = header_for(&index, &manifest, "shard.bin", 64);
        read_video_ref(&header, 0, 8).unwrap();
        header.blob_len += 1;
        assert!(
            read_video_ref(&header, 0, 8)
                .unwrap_err()
                .to_string()
                .contains("blob_len")
        );
    }

    #[test]
    fn replacement_and_evicted_reopen_reject_changed_generation() {
        let dir = tmp_dir("replace");
        let manifest = make_manifest(&dir, &[1; 64], "shard.bin");
        let index = write_manifest(&dir, &manifest);
        let header = header_for(&index, &manifest, "shard.bin", 64);
        read_video_ref(&header, 0, 8).unwrap();
        let path = dir.join("shard.col_vid_blob");
        let mtime = std::fs::metadata(&path).unwrap().modified().unwrap();
        let replacement = dir.join("replacement");
        std::fs::write(&replacement, [2; 64]).unwrap();
        File::options()
            .write(true)
            .open(&replacement)
            .unwrap()
            .set_modified(mtime)
            .unwrap();
        std::fs::rename(replacement, path).unwrap();
        assert!(read_video_ref(&header, 0, 8).is_err());
        HANDLES
            .get()
            .unwrap()
            .lock()
            .unwrap()
            .files
            .remove(&handle_key(
                &header.index,
                &header.dataset_id,
                &header.shard,
                &header.generation,
            ));
        assert!(read_video_ref(&header, 0, 8).is_err());
    }

    #[test]
    fn manifest_refreshes_same_path_and_metadata_is_bounded() {
        let dir = tmp_dir("refresh");
        let old = make_manifest(&dir, &[1; 64], "shard.bin");
        let index = write_manifest(&dir, &old);
        let old_header = header_for(&index, &old, "shard.bin", 64);
        read_video_ref(&old_header, 0, 8).unwrap();
        let new = make_manifest(&dir, &[2; 64], "shard.bin");
        write_manifest(&dir, &new);
        let header = header_for(&index, &new, "shard.bin", 64);
        assert_eq!(read_video_ref(&header, 0, 8).unwrap(), vec![2; 8]);
        assert!(read_video_ref(&old_header, 0, 8).is_err());
        for i in 0..16 {
            let path = dir.join(format!("index_{i}.json"));
            std::fs::write(&path, serde_json::to_vec(&new).unwrap()).unwrap();
            manifest_for(path.to_str().unwrap(), &header.dataset_id).unwrap();
        }
        assert!(MANIFESTS.get().unwrap().lock().unwrap().len() <= HANDLE_CACHE_CAPACITY);
    }

    #[test]
    fn remote_manifest_same_url_rejects_old_reference() {
        use std::io::{BufRead, Write};
        use std::net::TcpListener;

        for new_len in [64, 96] {
            let dir = tmp_dir(&format!("remote_manifest_{new_len}"));
            let shard = format!("shard_{}_{new_len}.bin", std::process::id());
            let old_blob = vec![1; 64];
            let new_blob = vec![2; new_len];
            let old = make_manifest(&dir, &old_blob, &shard);
            let new = make_manifest(&dir, &new_blob, &shard);
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let index = format!("http://{}/index.json", listener.local_addr().unwrap());
            let old_header = header_for(&index, &old, &shard, 64);
            let new_header = header_for(&index, &new, &shard, new_len as u64);
            let sidecar = format!("/{}", sidecar_filename(&shard, "col_vid_blob"));
            let new_json = serde_json::to_vec(&new).unwrap();
            let responses = vec![
                ("/index.json".to_string(), serde_json::to_vec(&old).unwrap()),
                (sidecar.clone(), old_blob.clone()),
                ("/index.json".to_string(), new_json.clone()),
                ("/index.json".to_string(), new_json.clone()),
                (sidecar, new_blob.clone()),
                ("/index.json".to_string(), new_json),
            ];
            let server = std::thread::spawn(move || {
                for (path, body) in responses {
                    let (mut stream, _) = listener.accept().unwrap();
                    stream
                        .set_read_timeout(Some(std::time::Duration::from_secs(5)))
                        .unwrap();
                    let mut reader = std::io::BufReader::new(&stream);
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    assert!(line.starts_with(&format!("GET {path} ")), "{line}");
                    loop {
                        line.clear();
                        assert!(reader.read_line(&mut line).unwrap() > 0);
                        if line == "\r\n" {
                            break;
                        }
                    }
                    write!(
                        stream,
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    )
                    .unwrap();
                    stream.write_all(&body).unwrap();
                }
            });

            assert_eq!(read_video_ref(&old_header, 0, 64).unwrap(), old_blob);
            let err = read_video_ref(&old_header, 0, 8).unwrap_err();
            assert!(err.to_string().contains("dataset mismatch"), "{err}");
            assert_eq!(
                read_video_ref(&new_header, 0, new_len as u64).unwrap(),
                new_blob
            );
            assert_eq!(read_video_ref(&new_header, 0, 8).unwrap(), vec![2; 8]);
            server.join().unwrap();
        }
    }

    #[test]
    fn manifest_replacement_after_read_is_not_cached_with_new_stamp() {
        let dir = tmp_dir("manifest_read_race");
        let old = make_manifest(&dir, &[1; 64], "shard.bin");
        let index = write_manifest(&dir, &old);
        let old_header = header_for(&index, &old, "shard.bin", 64);
        // Keep the sidecar unchanged: only manifest identity is republished.
        let mut new = old.clone();
        new.global_stats.total_tokens += 1;
        let replacement = dir.join("replacement.json");
        std::fs::write(&replacement, serde_json::to_vec(&new).unwrap()).unwrap();
        let target = PathBuf::from(&index);
        AFTER_MANIFEST_READ.with(|hook| {
            *hook.borrow_mut() = Some(Box::new(move || {
                std::fs::rename(replacement, target).unwrap();
            }));
        });

        let err = read_video_ref(&old_header, 0, 8).unwrap_err();
        assert!(
            err.to_string().contains("manifest changed during read"),
            "{err}"
        );
        assert!(
            !MANIFESTS
                .get()
                .unwrap()
                .lock()
                .unwrap()
                .contains_key(&index),
            "a raced manifest must not enter the cache"
        );
        let err = read_video_ref(&old_header, 0, 8).unwrap_err();
        assert!(err.to_string().contains("dataset mismatch"), "{err}");
        let new_header = header_for(&index, &new, "shard.bin", 64);
        assert_eq!(read_video_ref(&new_header, 0, 8).unwrap(), vec![1; 8]);
    }

    #[test]
    fn generation_hash_is_bound_to_open_fd() {
        let dir = tmp_dir("fd");
        let path = dir.join("blob");
        std::fs::write(&path, [1; 64]).unwrap();
        let file = File::open(&path).unwrap();
        let replacement = dir.join("replacement");
        std::fs::write(&replacement, [2; 64]).unwrap();
        std::fs::rename(replacement, path).unwrap();
        let meta = file.metadata().unwrap();
        verify_generation(&file, &meta, &hex::encode(Sha256::digest([1; 64]))).unwrap();
    }

    #[test]
    fn reference_detects_tampered_blob() {
        let dir = tmp_dir("tamper");
        let blob = vec![1u8; 512];
        let manifest = make_manifest(&dir, &blob, "shard_00000.bin");
        let index = write_manifest(&dir, &manifest);
        let header = header_for(&index, &manifest, "shard_00000.bin", blob.len() as u64);

        read_video_ref(&header, 0, 16).unwrap();
        let path = dir.join(sidecar_filename("shard_00000.bin", "col_vid_blob"));
        let now = std::fs::metadata(&path).unwrap().modified().unwrap();
        std::fs::write(&path, vec![2u8; 512]).unwrap();
        File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(now)
            .unwrap();
        let err = read_video_ref(&header, 0, 16).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData, "{err}");
    }
}
