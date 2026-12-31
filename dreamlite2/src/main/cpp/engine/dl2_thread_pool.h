#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace dl2 {

// Persistent worker thread pool eliminating per-call std::thread spawn/join overhead
// across Taef2Vae, GemmBackend CPU NEON, Dl2DitEngine, and Qwen35TE.
class Dl2ThreadPool {
public:
    static Dl2ThreadPool& global() {
        static Dl2ThreadPool pool;
        return pool;
    }

    int numThreads() const { return num_threads_; }

    void parallelFor(int total, const std::function<void(int, int)>& fn, int max_threads = 0) {
        if (total <= 0) return;
        int nt = (max_threads > 0) ? std::min(max_threads, num_threads_) : num_threads_;
        nt = std::min(nt, total);
        if (nt <= 1 || in_worker_) {
            fn(0, total);
            return;
        }

        std::unique_lock<std::mutex> call_lk(call_mu_);
        int chunk = (total + nt - 1) / nt;
        int active_workers = 0;

        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_fn_ = &fn;
            cur_total_ = total;
            cur_chunk_ = chunk;
            cur_nt_ = nt;
            for (int t = 1; t < nt; ++t) {
                if (t * chunk < total) ++active_workers;
            }
            pending_ = active_workers;
            ++gen_;
        }
        if (active_workers > 0) cv_work_.notify_all();

        // Main thread runs chunk 0
        fn(0, std::min(total, chunk));

        if (active_workers > 0) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [&]() { return pending_ == 0; });
        }
    }

private:
    Dl2ThreadPool() {
        int hw = (int)std::thread::hardware_concurrency();
        if (hw <= 0) hw = 4;
        num_threads_ = std::min(hw, 8);
        workers_.reserve(std::max(0, num_threads_ - 1));
        for (int t = 1; t < num_threads_; ++t) {
            workers_.emplace_back([this, t]() { workerLoop(t); });
        }
    }

    ~Dl2ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_work_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
    }

    void workerLoop(int tid) {
        in_worker_ = true;
        uint64_t seen_gen = 0;
        while (true) {
            const std::function<void(int, int)>* fn = nullptr;
            int s = 0, e = 0;
            bool run = false;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [&]() { return stop_ || gen_ != seen_gen; });
                if (stop_) return;
                seen_gen = gen_;
                if (tid < cur_nt_) {
                    s = tid * cur_chunk_;
                    e = std::min(cur_total_, s + cur_chunk_);
                    if (s < e) {
                        fn = cur_fn_;
                        run = true;
                    }
                }
            }
            if (run) {
                (*fn)(s, e);
                std::lock_guard<std::mutex> lk(mu_);
                if (--pending_ == 0) cv_done_.notify_one();
            }
        }
    }

    int num_threads_ = 4;
    std::vector<std::thread> workers_;
    std::mutex call_mu_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    const std::function<void(int, int)>* cur_fn_ = nullptr;
    int cur_total_ = 0;
    int cur_chunk_ = 0;
    int cur_nt_ = 0;
    int pending_ = 0;
    uint64_t gen_ = 0;
    bool stop_ = false;
    static inline thread_local bool in_worker_ = false;
};

}  // namespace dl2
