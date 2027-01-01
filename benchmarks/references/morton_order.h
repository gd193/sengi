#pragma once

#include <functional>
#include <vector>

struct CUstream_st;
struct Fixture;

// Own the scratch for one resident batch. The query keeps its original buffer
// bindings. Gathers fill its input buffers and scatters restore caller order.
class MortonBatch {
  public:
    explicit MortonBatch(int count, bool useBoxCenters = false);
    ~MortonBatch();
    MortonBatch(const MortonBatch &) = delete;
    MortonBatch &operator=(const MortonBatch &) = delete;

    template <class T> void input(T *pointer, int rowBytes = sizeof(T)) {
        if (pointer)
            addField(const_cast<void *>(static_cast<const void *>(pointer)), rowBytes, false);
    }
    template <class T> void output(T *pointer, int rowBytes = sizeof(T)) {
        if (pointer)
            addField(pointer, rowBytes, true);
    }
    enum class Timing { Graph, Stream };
    std::vector<double> measure(CUstream_st *stream, const Fixture &fixture,
                                const std::function<void()> &query, Timing timing = Timing::Graph);

  private:
    struct Storage;
    Storage *storage;
    bool useBoxCenters;
    void addField(void *pointer, int rowBytes, bool output);
};
