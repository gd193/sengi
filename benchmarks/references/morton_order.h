#pragma once

#include <functional>
#include <vector>

struct CUstream_st;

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
    std::vector<double> measure(CUstream_st *stream, int warmups, int launches, int repeats,
                                const std::function<void()> &query);

  private:
    struct Storage;
    Storage *storage;
    bool useBoxCenters;
    void addField(void *pointer, int rowBytes, bool output);
};
