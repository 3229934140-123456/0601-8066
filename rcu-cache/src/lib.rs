//! # RCU 配置缓存 — 读多写极少场景下的高性能并发缓存
//!
//! 基于 QSBR (Quiescent-State-Based Reclamation) 的读-复制-更新 (RCU) 实现。
//! 在数十核机器上，传统 RwLock 的读吞吐会因为缓存行竞争（cache line bouncing）
//! 而无法线性扩展；本实现让读侧做到**完全不使用任何原子操作或加锁**，
//! 几乎零开销地访问数据。
//!
//!
//! ┌─────────────────────────────────────────────────────────────────────┐
//! │                    核心问题一：读侧为何零开销                        │
//! ├─────────────────────────────────────────────────────────────────────┤
//! │                                                                     │
//! │  1. RwLock 的读操作到底慢在哪里？                                    │
//! │  ─────────────────────────────────────                               │
//! │  RwLock 内部维护一个原子计数器（读者数量）和一个排他标志。            │
//! │  每个读者执行 read_lock() 时必须执行 AtomicUsize::fetch_add(1)，     │
//! │  这是一条带 LOCK 前缀的 xadd 指令。LOCK 前缀的语义要求 CPU          │
//! │  获取该缓存行所在的独占所有权（MESI 协议中的 Exclusive 状态），      │
//! │  导致该缓存行在所有核的 L1/L2 缓存中被失效（invalidate）。           │
//! │                                                                     │
//! │  当 N 个核并发读时：                                                 │
//! │    核 0 做 fetch_add → 缓存行独占 → 核 1~N-1 的副本失效             │
//! │    核 1 做 fetch_add → 抢占独占权 → 核 0,2~N-1 的副本失效          │
//! │    核 2 做 fetch_add → 抢占独占权 → 核 0~1,3~N-1 的副本失效        │
//! │    ...                                                              │
//! │  每一次 fetch_add 都触发一次跨核缓存一致性流量（数十到数百纳秒），   │
//! │  N 个核的总延迟为 O(N) 的缓存行乒乓（cache line ping-pong），        │
//! │  吞吐完全无法随核数线性扩展，在 32+ 核上反而可能比单核更慢。         │
//! │                                                                     │
//! │  2. RCU 的读操作为什么能做到零开销？                                 │
//! │  ─────────────────────────────────────────                           │
//! │  RCU 的读路径只做一件事：从 AtomicPtr 中 load 一个指针。             │
//! │                                                                     │
//! │  self.data.load(Ordering::Acquire)                                  │
//! │                                                                     │
//! │  在 x86-64 上，这条语句编译为：                                      │
//! │    mov rax, [rdi]        ; 一条普通的对齐内存读取                    │
//! │                                                                     │
//! │  没有 LOCK 前缀，没有内存屏障，没有任何会触发缓存一致性协议的操作。  │
//! │  关键原理：                                                          │
//! │                                                                     │
//! │  (a) 指针所在的缓存行在写操作发生前是只读的。                        │
//! │      MESI 协议允许多个核同时持有同一缓存行的 Shared 状态，           │
//! │      各核从自己的 L1 缓存读取，延迟仅 ~1ns，无需任何跨核通信。       │
//! │                                                                     │
//! │  (b) 写操作（指针替换）是极罕见的。                                  │
//! │      仅在写操作发生的瞬间，该缓存行才会被写者独占，                  │
//! │      导致读者侧的缓存行失效一次。但此后缓存行再次回到 Shared 状态，  │
//! │      后续的读操作又变为零开销。                                      │
//! │                                                                     │
//! │  (c) 读者不修改任何共享状态。                                        │
//! │      不递增计数器、不设置标志位、不执行任何 store 操作。              │
//! │      因此不会导致缓存行在核间迁移，完全消除了 cache line bouncing。   │
//! │                                                                     │
//! │  对比总结：                                                          │
//! │  ┌──────────┬──────────────────────┬──────────────────────┐          │
//! │  │          │ RwLock read_lock()   │ RCU read()           │          │
//! │  ├──────────┼──────────────────────┼──────────────────────┤          │
//! │  │ 指令     │ lock xadd (LOCK前缀) │ mov (普通读取)       │          │
//! │  │ 延迟     │ ~40-100ns (跨核)     │ ~1ns (L1命中)        │          │
//! │  │ 缓存影响 │ 使其他核副本失效     │ 无影响               │          │
//! │  │ 可扩展性 │ O(N) 乒乓，不可扩展  │ O(1)，完美线性扩展   │          │
//! │  └──────────┴──────────────────────┴──────────────────────┘          │
//! │                                                                     │
//! └─────────────────────────────────────────────────────────────────────┘
//!
//!
//! ┌─────────────────────────────────────────────────────────────────────┐
//! │                核心问题二：写侧如何安全回收旧版本内存                │
//! ├─────────────────────────────────────────────────────────────────────┤
//! │                                                                     │
//! │  写者替换指针后，可能仍有读者正在使用旧版本数据。直接释放会导致      │
//! │  use-after-free。RCU 使用"宽限期"（grace period）机制解决此问题。   │
//! │                                                                     │
//! │  本实现采用 QSBR（基于静默状态的回收）策略：                         │
//! │                                                                     │
//! │  ┌───────────────────────────────────────────────────────────┐      │
//! │  │  时间线                                                   │      │
//! │  │                                                           │      │
//! │  │  线程 A:  [----读旧版本----]退出临界区  [静默报告:epoch=E+1] │      │
//! │  │  线程 B:  [---读旧版本---]退出临界区 [静默报告:epoch=E+1]   │      │
//! │  │  线程 C:       [===========长时间临界区===========]退出[报告] │      │
//! │  │                    ↑                    ↑                ↑      │
//! │  │               写者替换指针          宽限期等待中     最后一个    │
//! │  │               global_epoch→E+1                       线程报告   │
//! │  │                                                          │      │
//! │  │  写者:  [swap指针] [推进epoch] [等待所有线程报告≥E+1] [释放]   │      │
//! │  └───────────────────────────────────────────────────────────┘      │
//! │                                                                     │
//! │  完整流程：                                                          │
//! │                                                                     │
//! │  1. 写者创建数据的完整副本（Copy），在新副本上执行修改（Update）。   │
//! │                                                                     │
//! │  2. 写者用原子 swap 操作将全局指针从旧版本替换为新版本。             │
//! │     此刻起，新的读者将看到新版本；但之前已加载旧指针的读者           │
//! │     仍在使用旧版本。                                                │
//! │                                                                     │
//! │  3. 写者推进全局纪元 global_epoch，从 E 变为 E+1。                   │
//! │     并将 (E, old_ptr) 记入待释放列表。                               │
//! │                                                                     │
//! │  4. 写者等待宽限期结束：遍历所有注册线程，检查每个线程的             │
//! │     quiescent_epoch 是否 ≥ E+1。                                    │
//! │                                                                     │
//! │     "quiescent_epoch ≥ E+1" 意味着该线程在 epoch E+1 已经生效后，   │
//! │     主动报告了自己处于"静默状态"——即不在任何 RCU 读侧临界区中。      │
//! │                                                                     │
//! │  5. 为什么这就安全了？关键推理：                                     │
//! │                                                                     │
//! │     (a) 线程只能在静默状态下调用 quiescent()，即在调用时，           │
//! │         该线程不持有任何通过 read() 获得的引用。                     │
//! │                                                                     │
//! │     (b) 如果 quiescent_epoch ≥ E+1，说明该线程在 epoch E+1         │
//! │         生效之后，至少经历过一次"不在临界区"的状态。                 │
//! │                                                                     │
//! │     (c) 线程在临界区中持有的引用必然是在进入临界区时通过            │
//! │         load 指针获得的。如果在 epoch E+1 之后线程报告了静默，       │
//! │         说明线程已经退出了那个可能持有旧引用的临界区。               │
//! │         退出后，线程不再使用旧数据。                                │
//! │                                                                     │
//! │     (d) 退出临界区后若线程再次进入，会重新 load 指针，              │
//! │         由于指针已被替换，将看到新版本，不会再访问旧版本。           │
//! │                                                                     │
//! │  6. 所有线程都满足 quiescent_epoch ≥ E+1 后，宽限期结束。           │
//! │     此时没有任何线程可能持有旧版本引用，写者安全地释放旧版本内存。    │
//! │                                                                     │
//! │  线程退出时的处理：                                                  │
//! │  ThreadToken 基于 Arc，线程退出时 Arc 的强引用计数归零，              │
//! │  缓存中持有的 Weak 引用 upgrade() 返回 None，                       │
//! │  写者将已退出线程从注册列表中移除，不会无限等待。                     │
//! │                                                                     │
//! └─────────────────────────────────────────────────────────────────────┘
//!
//!
//! # 用法示例
//!
//! ```
//! use rcu_cache::RcuCache;
//!
//! let cache = RcuCache::new();
//!
//! // 每个读线程注册一个 token
//! let token = cache.register_thread();
//!
//! // 写入配置（极少发生）
//! cache.insert("timeout_ms", 5000u32);
//!
//! // 读取配置（零开销，无锁无原子操作）
//! {
//!     let reader = cache.read();
//!     if let Some(&val) = reader.get("timeout_ms") {
//!         assert_eq!(val, 5000);
//!     }
//! }
//!
//! // 离开临界区后报告静默状态
//! cache.quiescent(&token);
//!
//! // 更新配置
//! cache.insert("timeout_ms", 10000u32);
//!
//! // 再次读取
//! let reader = cache.read();
//! assert_eq!(*reader.get("timeout_ms").unwrap(), 10000);
//! ```

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

struct CacheInner<K, V> {
    map: HashMap<K, V>,
}

struct ThreadTokenInner {
    quiescent_epoch: AtomicU64,
}

/// 每线程 QSBR 令牌。
///
/// 每个需要读取缓存的线程必须持有一个 `ThreadToken`。
/// 当线程不再持有任何从 `RcuCache::read()` 获得的引用时，
/// 调用 `RcuCache::quiescent(&token)` 报告静默状态。
///
/// 线程退出时 Drop 此 token，写者会自动跳过已退出线程。
pub struct ThreadToken {
    inner: Arc<ThreadTokenInner>,
}

/// 零开销的读侧引用。
///
/// 通过 `RcuCache::read()` 获取，实现了 `Deref<Target = HashMap<K, V>>`，
/// 可以像普通 `&HashMap` 一样使用。
///
/// **安全约束**：持有 `CacheRef` 期间，不得调用 `RcuCache::quiescent()`，
/// 否则写者可能过早回收旧版本内存，导致未定义行为。
pub struct CacheRef<'a, K, V> {
    map: &'a HashMap<K, V>,
}

impl<'a, K, V> std::ops::Deref for CacheRef<'a, K, V> {
    type Target = HashMap<K, V>;

    fn deref(&self) -> &Self::Target {
        self.map
    }
}

/// RCU 配置缓存。
///
/// 适用场景：读操作极其频繁（每秒数百万次）、写操作极少（每小时数次），
/// 需要在数十核机器上线性扩展读吞吐。
///
/// # 内部结构
///
/// ```text
/// ┌──────────────────────────────────────────────────┐
/// │ RcuCache                                         │
/// │                                                  │
/// │  data: AtomicPtr ──→ CacheInner { HashMap }      │  ← 读者只读这个指针
/// │                                                  │
/// │  global_epoch: AtomicU64                         │  ← 写者推进纪元
/// │  threads: Vec<Weak<ThreadTokenInner>>             │  ← 注册线程列表
/// │  pending_frees: Vec<(epoch, *mut CacheInner)>    │  ← 待释放的旧版本
/// └──────────────────────────────────────────────────┘
/// ```
pub struct RcuCache<K, V> {
    data: AtomicPtr<CacheInner<K, V>>,
    global_epoch: AtomicU64,
    threads: Mutex<Vec<Weak<ThreadTokenInner>>>,
    pending_frees: Mutex<Vec<(u64, *mut CacheInner<K, V>)>>,
}

impl<K, V> RcuCache<K, V> {
    /// 创建一个空的 RCU 缓存。
    pub fn new() -> Self {
        let initial = Box::new(CacheInner {
            map: HashMap::new(),
        });
        Self {
            data: AtomicPtr::new(Box::into_raw(initial)),
            global_epoch: AtomicU64::new(0),
            threads: Mutex::new(Vec::new()),
            pending_frees: Mutex::new(Vec::new()),
        }
    }

    /// 注册当前线程到 QSBR 机制。
    ///
    /// 每个需要读取缓存的线程都必须调用此方法一次，
    /// 并在整个线程生命周期内持有返回的 `ThreadToken`。
    pub fn register_thread(&self) -> ThreadToken {
        let inner = Arc::new(ThreadTokenInner {
            quiescent_epoch: AtomicU64::new(self.global_epoch.load(Ordering::Acquire)),
        });
        let mut threads = self.threads.lock().unwrap();
        threads.retain(|w| w.strong_count() > 0);
        threads.push(Arc::downgrade(&inner));
        ThreadToken { inner }
    }

    /// 报告当前线程处于静默状态。
    ///
    /// **调用前提**：当前线程不持有任何从 `read()` 获得的 `CacheRef`。
    ///
    /// 典型用法是在事件循环的每轮迭代结束时调用，
    /// 或在处理完一个请求后调用。
    pub fn quiescent(&self, token: &ThreadToken) {
        let epoch = self.global_epoch.load(Ordering::Acquire);
        token.inner.quiescent_epoch.store(epoch, Ordering::Release);
    }

    /// 零开销地读取缓存数据。
    ///
    /// 在 x86-64 上，整个读路径编译为一条 `mov` 指令加上 HashMap 查找，
    /// 没有任何原子操作、锁或内存屏障。
    ///
    /// 返回的 `CacheRef` 实现了 `Deref<Target = HashMap<K, V>>`，
    /// 可以直接使用 HashMap 的所有只读方法。
    ///
    /// # 安全性
    ///
    /// 持有 `CacheRef` 期间，不得对同一缓存调用 `quiescent()`。
    pub fn read(&self) -> CacheRef<'_, K, V> {
        let ptr = self.data.load(Ordering::Acquire);
        unsafe { CacheRef { map: &(*ptr).map } }
    }

    /// 使用闭包更新缓存（Copy-Update-Swap 模式）。
    ///
    /// 闭包接收当前 HashMap 的不可变引用，返回一个全新的 HashMap。
    /// 原始数据不会被修改——这正是"读-复制-更新"中"复制"的含义。
    ///
    /// 此方法会阻塞，直到所有读者都通过宽限期，旧版本被安全释放。
    pub fn update<F>(&self, f: F)
    where
        F: FnOnce(&HashMap<K, V>) -> HashMap<K, V>,
    {
        let old_ptr = self.data.load(Ordering::Acquire);
        let new_inner = Box::new(CacheInner {
            map: unsafe { f(&(*old_ptr).map) },
        });
        let new_ptr = Box::into_raw(new_inner);

        let old_ptr = self.data.swap(new_ptr, Ordering::AcqRel);

        let epoch = self.global_epoch.fetch_add(1, Ordering::AcqRel);

        {
            let mut pending = self.pending_frees.lock().unwrap();
            pending.push((epoch, old_ptr));
        }

        self.wait_for_grace_period(epoch);
        self.reclaim_up_to(epoch);
    }

    /// 插入一个键值对（内部会复制整个 HashMap）。
    ///
    /// 由于写操作极少，复制开销可忽略不计。
    pub fn insert(&self, key: K, value: V)
    where
        K: Clone + Eq + Hash,
        V: Clone,
    {
        self.update(|map| {
            let mut new_map = map.clone();
            new_map.insert(key, value);
            new_map
        });
    }

    /// 移除一个键（内部会复制整个 HashMap）。
    pub fn remove(&self, key: &K)
    where
        K: Clone + Eq + Hash,
        V: Clone,
    {
        self.update(|map| {
            let mut new_map = map.clone();
            new_map.remove(key);
            new_map
        });
    }

    /// 等待宽限期结束：所有注册线程的 quiescent_epoch 都 > target_epoch。
    ///
    /// 推理链：
    ///   全局纪元在 swap 指针之后推进，从 E 变为 E+1。
    ///   fetch_add 返回旧值 E，所以 target_epoch = E。
    ///   我们等待所有线程的 quiescent_epoch ≥ E+1，即 > E。
    ///   这意味着每个线程都在指针替换之后，至少经历过一次不在临界区的状态，
    ///   因此不可能仍在使用旧版本数据。
    fn wait_for_grace_period(&self, target_epoch: u64) {
        loop {
            let mut threads = self.threads.lock().unwrap();
            let mut all_passed = true;

            threads.retain(|weak| {
                if let Some(inner) = weak.upgrade() {
                    let qe = inner.quiescent_epoch.load(Ordering::Acquire);
                    if qe <= target_epoch {
                        all_passed = false;
                    }
                    true
                } else {
                    false
                }
            });

            if all_passed {
                return;
            }

            drop(threads);
            std::thread::yield_now();
        }
    }

    /// 回收所有宽限期已结束的旧版本。
    fn reclaim_up_to(&self, completed_epoch: u64) {
        let mut pending = self.pending_frees.lock().unwrap();
        let mut remaining = Vec::new();
        for (epoch, ptr) in pending.drain(..) {
            if epoch <= completed_epoch {
                unsafe {
                    drop(Box::from_raw(ptr));
                }
            } else {
                remaining.push((epoch, ptr));
            }
        }
        *pending = remaining;
    }
}

impl<K, V> Default for RcuCache<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K, V> Drop for RcuCache<K, V> {
    fn drop(&mut self) {
        let ptr = *self.data.get_mut();
        unsafe {
            drop(Box::from_raw(ptr));
        }
        for (_, ptr) in self.pending_frees.get_mut().unwrap().drain(..) {
            unsafe {
                drop(Box::from_raw(ptr));
            }
        }
    }
}

unsafe impl<K: Send + Sync, V: Send + Sync> Send for RcuCache<K, V> {}
unsafe impl<K: Send + Sync, V: Send + Sync> Sync for RcuCache<K, V> {}
unsafe impl Send for ThreadToken {}
unsafe impl Sync for ThreadToken {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::sync::Arc;
    use std::thread;

    #[test]
    fn basic_insert_and_read() {
        let cache = RcuCache::new();
        let token = cache.register_thread();

        cache.insert("key1", 42u32);
        cache.quiescent(&token);

        let reader = cache.read();
        assert_eq!(*reader.get("key1").unwrap(), 42u32);
        assert_eq!(reader.len(), 1);
    }

    #[test]
    fn update_replaces_data() {
        let cache = RcuCache::new();
        let token = cache.register_thread();

        cache.insert("key1", 1u32);
        cache.quiescent(&token);

        cache.insert("key1", 2u32);
        cache.quiescent(&token);

        let reader = cache.read();
        assert_eq!(*reader.get("key1").unwrap(), 2u32);
    }

    #[test]
    fn remove_key() {
        let cache = RcuCache::new();
        let token = cache.register_thread();

        cache.insert("key1", 1u32);
        cache.quiescent(&token);

        cache.remove(&"key1");
        cache.quiescent(&token);

        let reader = cache.read();
        assert!(reader.get("key1").is_none());
    }

    #[test]
    fn concurrent_reads() {
        let cache = Arc::new(RcuCache::new());
        cache.insert("counter", 0u64);

        let read_count = Arc::new(AtomicUsize::new(0));
        let num_threads = 8;
        let reads_per_thread = 100_000;

        let mut handles = Vec::new();
        for _ in 0..num_threads {
            let cache = Arc::clone(&cache);
            let read_count = Arc::clone(&read_count);
            let handle = thread::spawn(move || {
                let token = cache.register_thread();
                for _ in 0..reads_per_thread {
                    let reader = cache.read();
                    let _val = reader.get("counter").unwrap();
                    drop(reader);
                    read_count.fetch_add(1, Ordering::Relaxed);
                }
                cache.quiescent(&token);
            });
            handles.push(handle);
        }

        for handle in handles {
            handle.join().unwrap();
        }

        assert_eq!(
            read_count.load(Ordering::Relaxed),
            num_threads * reads_per_thread
        );
    }

    #[test]
    fn concurrent_read_write() {
        let cache = Arc::new(RcuCache::new());
        cache.insert("value", 0u64);

        let num_readers = 4;
        let num_writers = 2;
        let reads_per_thread = 50_000;
        let writes_per_thread = 100;

        let mut handles = Vec::new();

        for _ in 0..num_readers {
            let cache = Arc::clone(&cache);
            let handle = thread::spawn(move || {
                let token = cache.register_thread();
                for _ in 0..reads_per_thread {
                    let reader = cache.read();
                    let _val = reader.get("value").copied().unwrap_or(0);
                    drop(reader);
                    cache.quiescent(&token);
                }
            });
            handles.push(handle);
        }

        for w in 0..num_writers {
            let cache = Arc::clone(&cache);
            let handle = thread::spawn(move || {
                for i in 0..writes_per_thread {
                    cache.insert("value", (w * writes_per_thread + i) as u64);
                }
            });
            handles.push(handle);
        }

        for handle in handles {
            handle.join().unwrap();
        }
    }

    #[test]
    fn thread_exit_does_not_block_writer() {
        let cache = Arc::new(RcuCache::new());

        let (tx, rx) = std::sync::mpsc::channel();

        let cache_clone = Arc::clone(&cache);
        let reader_handle = thread::spawn(move || {
            let _token = cache_clone.register_thread();
            tx.send(()).unwrap();
            thread::sleep(std::time::Duration::from_millis(50));
        });

        rx.recv().unwrap();
        reader_handle.join().unwrap();

        cache.insert("after_exit", 999u32);

        let token = cache.register_thread();
        let reader = cache.read();
        assert_eq!(*reader.get("after_exit").unwrap(), 999u32);
        cache.quiescent(&token);
    }

    #[test]
    fn empty_cache() {
        let cache: RcuCache<String, i32> = RcuCache::new();
        let token = cache.register_thread();

        let reader = cache.read();
        assert!(reader.is_empty());
        cache.quiescent(&token);
    }

    #[test]
    fn multiple_keys() {
        let cache = RcuCache::new();
        let token = cache.register_thread();

        for i in 0..100 {
            cache.insert(format!("key_{i}"), i as u32);
        }
        cache.quiescent(&token);

        let reader = cache.read();
        assert_eq!(reader.len(), 100);
        for i in 0..100 {
            assert_eq!(*reader.get(&format!("key_{i}")).unwrap(), i as u32);
        }
    }

    #[test]
    fn update_with_closure() {
        let cache = RcuCache::new();
        let token = cache.register_thread();

        cache.insert("a", 1u32);
        cache.insert("b", 2u32);
        cache.quiescent(&token);

        cache.update(|map| {
            let mut new_map = map.clone();
            new_map.insert("a", 10u32);
            new_map.insert("c", 3u32);
            new_map
        });

        let reader = cache.read();
        assert_eq!(*reader.get("a").unwrap(), 10);
        assert_eq!(*reader.get("b").unwrap(), 2);
        assert_eq!(*reader.get("c").unwrap(), 3);
        cache.quiescent(&token);
    }
}
