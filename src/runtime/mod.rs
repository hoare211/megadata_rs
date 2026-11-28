pub(crate) mod align;
pub(crate) mod ffi_dlpack;
pub(crate) mod mixer;
pub(crate) mod mm_sidecar;
pub(crate) mod sampler;
pub(crate) mod stream;
pub(crate) mod video_blob; // P3b：video blob 按需读（进程级句柄注册表 + FFI 读原语） // P3c：三模态对齐 join（ts token 解码 + (sid,window) 归并）
pub(crate) mod video_ref; // A6：跨进程视频引用协议（身份/代际校验 + 有界句柄缓存）
