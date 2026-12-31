// Native consumer of the producer in examples/metal_dlpack.mojo.
// Use the DLPack ABI from the project's Arrow dependency.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <arrow/c/dlpack_abi.h>
#include <assert.h>
#include <dlfcn.h>
#include <stdio.h>
#include <string.h>

typedef intptr_t (*Producer)(intptr_t, intptr_t);

static DLManagedTensorVersioned *produce(Producer entry, intptr_t mode, intptr_t limit) {
    return (DLManagedTensorVersioned *)entry(mode, limit);
}

static void check(DLManagedTensorVersioned *handle, int rows, int cols,
                  int bits, bool column_major, const void *expected) {
    assert(handle && handle->version.major == 1 && handle->version.minor == 2);
    assert(handle->manager_ctx && handle->deleter);
    assert(handle->flags == DLPACK_FLAG_BITMASK_IS_COPIED);
    DLTensor tensor = handle->dl_tensor;
    assert(tensor.device.device_type == kDLMetal && tensor.device.device_id == 0);
    assert(tensor.dtype.code == kDLFloat && tensor.dtype.bits == bits);
    assert(tensor.dtype.lanes == 1 && tensor.ndim == 2 && tensor.byte_offset == 0);
    assert(tensor.shape[0] == rows && tensor.shape[1] == cols);
    assert(tensor.strides[0] == (column_major ? 1 : cols));
    assert(tensor.strides[1] == (column_major ? rows : 1));
    if (!rows) {
        assert(!tensor.data);
        return;
    }

    // A CPU pointer mislabeled as kDLMetal cannot pass this consumer.
    id<MTLBuffer> source = (__bridge id<MTLBuffer>)tensor.data;
    size_t size = (size_t)rows * cols * bits / 8;
    assert(source.length == size);
    assert(source.device.registryID == MTLCreateSystemDefaultDevice().registryID);
    id<MTLBuffer> result = [source.device newBufferWithLength:size
                                                     options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> queue = [source.device newCommandQueue];
    id<MTLCommandBuffer> command = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
    [blit copyFromBuffer:source sourceOffset:0 toBuffer:result destinationOffset:0 size:size];
    [blit endEncoding];
    [command commit];
    [command waitUntilCompleted];
    assert(command.status == MTLCommandBufferStatusCompleted);
    assert(memcmp(result.contents, expected, size) == 0);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        assert(argc == 3);
        void *library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
        if (!library) {
            fprintf(stderr, "%s\n", dlerror());
            return 1;
        }
        Producer entry = (Producer)dlsym(library, "example_metal_tensor");
        assert(entry);
        if (strcmp(argv[2], "reject") == 0) {
            assert(!produce(entry, 0, -1));
            puts("Rejected unavailable Metal target, device or budget");
            return 0;
        }
        assert(!produce(entry, 0, -2));
        assert(!produce(entry, 0, 23));
        assert(!produce(entry, 1, 47));
        DLManagedTensorVersioned *first;
        DLManagedTensorVersioned *second;
        @autoreleasepool {
            first = produce(entry, 0, 24);
            second = produce(entry, 0, -1);
        }
        assert(first && second && first->dl_tensor.data != second->dl_tensor.data);
        const float row_major[] = {1, 4, 2, 5, 3, 6};
        check(first, 3, 2, 32, false, row_major);
        // A consumer is free to mutate the independent copy.
        memset([(__bridge id<MTLBuffer>)first->dl_tensor.data contents], 0, 24);
        first->deleter(first);
        check(second, 3, 2, 32, false, row_major);
        second->deleter(second);

        const double column_major[] = {1, 2, 3, 4, 5, 6};
        DLManagedTensorVersioned *wide = produce(entry, 1, 48);
        check(wide, 3, 2, 64, true, column_major);
        wide->deleter(wide);
        DLManagedTensorVersioned *empty = produce(entry, 2, 0);
        check(empty, 0, 2, 32, false, NULL);
        empty->deleter(empty);
        const float slice[] = {1, 2, 3};
        DLManagedTensorVersioned *one = produce(entry, 3, 12);
        check(one, 3, 1, 32, false, slice);
        one->deleter(one);
        // A rejecting consumer releases immediately, without submitting work.
        for (int i = 0; i < 32; ++i) {
            __weak id<MTLBuffer> observed;
            @autoreleasepool {
                DLManagedTensorVersioned *unused = produce(entry, 0, 24);
                assert(unused);
                observed = (__bridge id<MTLBuffer>)unused->dl_tensor.data;
                assert(observed != nil);
                unused->deleter(unused);
            }
            assert(observed == nil);
        }
        puts("Metal DLPack passed native GPU copies, layout, budgets and release");
    }
    return 0;
}
