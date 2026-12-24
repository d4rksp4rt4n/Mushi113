#ifndef PS2_VIF1_WORKER_H
#define PS2_VIF1_WORKER_H

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <iostream>
#include <mutex>
#include <thread>

// Runs VIF1 and GIF transfers (and with them VU1 and the GS register frontend) in order on one thread, so the
// EE does not wait for them. A job must own its input: the EE may overwrite the source as soon as it is queued.
// Everything a job can change must be read after sync().
class Vif1Worker
{
public:
    Vif1Worker() : m_thread([this]() { loop(); }) {}

    ~Vif1Worker()
    {
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_stop = true;
        }
        m_wake.notify_one();
        m_thread.join();
    }

    Vif1Worker(const Vif1Worker &) = delete;
    Vif1Worker &operator=(const Vif1Worker &) = delete;

    [[nodiscard]] bool isCurrentThread() const { return std::this_thread::get_id() == m_thread.get_id(); }

    void push(std::function<void()> job)
    {
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            m_jobs.push_back(std::move(job));
            m_pushed.fetch_add(1u, std::memory_order_release);
        }
        m_wake.notify_one();
    }

    [[nodiscard]] uint64_t pushed() const { return m_pushed.load(std::memory_order_acquire); }

    // Waits until the first `target` jobs have finished; does nothing on the worker itself.
    void waitFor(uint64_t target)
    {
        if (m_done.load(std::memory_order_acquire) >= target || isCurrentThread())
            return;
        std::unique_lock<std::mutex> lock(m_mutex);
        m_progress.wait(lock, [&]() { return m_done.load(std::memory_order_relaxed) >= target; });
    }

    void sync() { waitFor(pushed()); }

private:
    void loop()
    {
        std::unique_lock<std::mutex> lock(m_mutex);
        for (;;)
        {
            m_wake.wait(lock, [this]() { return m_stop || !m_jobs.empty(); });
            if (m_jobs.empty())
                return;
            std::function<void()> job = std::move(m_jobs.front());
            m_jobs.pop_front();
            lock.unlock();
            try
            {
                job();
            }
            catch (const std::exception &e)
            {
                std::cerr << "[vif1] transfer failed: " << e.what() << std::endl;
            }
            job = nullptr;
            lock.lock();
            m_done.fetch_add(1u, std::memory_order_release);
            m_progress.notify_all();
        }
    }

    std::mutex m_mutex;
    std::condition_variable m_wake;
    std::condition_variable m_progress;
    std::deque<std::function<void()>> m_jobs;
    std::atomic<uint64_t> m_pushed{0};
    std::atomic<uint64_t> m_done{0};
    bool m_stop = false;
    std::thread m_thread; // last: it uses everything above
};

#endif // PS2_VIF1_WORKER_H
