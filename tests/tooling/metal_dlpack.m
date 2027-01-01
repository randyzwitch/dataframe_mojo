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

typedef intptr_t (*Reader)(intptr_t);
static int releases;

static void release_tensor(DLManagedTensorVersioned *tensor) {
    ++releases;
    if (tensor->manager_ctx) {
        // Poison the original bytes before Mojo checks its dataframe.
        memset(tensor->manager_ctx, 0, 24);
    }
}

static void expect_import(Reader read_tensor, DLManagedTensorVersioned value,
                          intptr_t expected) {
    releases = 0;
    value.deleter = release_tensor;
    assert(read_tensor((intptr_t)&value) == expected);
    assert(releases == 1);
}

static void check_import(Reader read_tensor, Producer entry, bool unavailable) {
    assert(read_tensor(0) == 0);
    int64_t shape[] = {3, 2};
    int64_t strides[] = {2, 1};
    DLManagedTensorVersioned value = {
        .version = {1, 2},
        .flags = DLPACK_FLAG_BITMASK_READ_ONLY,
        .dl_tensor = {
            .device = {kDLMetal, 0},
            .ndim = 2,
            .dtype = {kDLFloat, 32, 1},
            .shape = shape, .strides = strides, .byte_offset = 8,
        },
    };
    if (unavailable) {
        shape[0] = 0;
        expect_import(read_tensor, value, 0);
        return;
    }
    const float values[] = {1, 4, 2, 5, 3, 6};
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLBuffer> src = [device newBufferWithBytes:values length:sizeof(values)
                                         options:MTLResourceStorageModeShared];
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> buffer =
        [device newBufferWithLength:32 options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLCommandBuffer> command = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
    [blit copyFromBuffer:src sourceOffset:0 toBuffer:buffer destinationOffset:8 size:24];
    [blit endEncoding];
    [command commit];
    [command waitUntilCompleted];
    assert(command.status == MTLCommandBufferStatusCompleted);
    value.dl_tensor.data = (__bridge void *)buffer;
    value.manager_ctx = (unsigned char *)buffer.contents + 8;
    expect_import(read_tensor, value, 32);
    memcpy(value.manager_ctx, values, 24);
    value.manager_ctx = NULL;
    // Producers with externally managed storage can omit the callback.
    assert(read_tensor((intptr_t)&value) == 32);
    DLManagedTensorVersioned bad = value;
    bad.flags = 4;
    expect_import(read_tensor, bad, 0);
    bad = value;
    bad.dl_tensor.ndim = 1;
    expect_import(read_tensor, bad, 0);
    bad = value;
    bad.dl_tensor.shape = NULL;
    expect_import(read_tensor, bad, 0);
    bad = value;
    bad.dl_tensor.dtype.lanes = 2;
    expect_import(read_tensor, bad, 0);
    bad = value;
    bad.dl_tensor.byte_offset = 12;
    expect_import(read_tensor, bad, 0);
    bad.dl_tensor.byte_offset = 1;
    expect_import(read_tensor, bad, 0);
    bad.dl_tensor.byte_offset = UINT64_MAX - 7;
    expect_import(read_tensor, bad, 0);
    bad = value;
    bad.dl_tensor.strides = NULL;
    expect_import(read_tensor, bad, 0);
    bad.version.minor = 1;
    expect_import(read_tensor, bad, 32);
    bad = value;
    bad.version.major = 2;
    expect_import(read_tensor, bad, 0);
    bad = value;
    bad.dl_tensor.device.device_type = kDLCPU;
    expect_import(read_tensor, bad, 0);
    bad = value;
    bad.dl_tensor.device.device_id = 1;
    expect_import(read_tensor, bad, 0);
    bad = value;
    bad.dl_tensor.dtype.bits = 16;
    expect_import(read_tensor, bad, 0);
    bad = value;
    bad.dl_tensor.data = NULL;
    expect_import(read_tensor, bad, 0);
    __attribute__((objc_precise_lifetime)) id<MTLBuffer> hidden =
        [device newBufferWithLength:32 options:MTLResourceStorageModePrivate];
    assert(hidden);
    bad.dl_tensor.data = (__bridge void *)hidden;
    expect_import(read_tensor, bad, 0);
    strides[0] = -1;
    expect_import(read_tensor, value, 0);
    strides[0] = 2;
    shape[0] = INT64_MAX;
    expect_import(read_tensor, value, 0);
    shape[0] = -1;
    expect_import(read_tensor, value, 0);
    shape[0] = 3;
    shape[1] = 1;
    expect_import(read_tensor, value, 0);
    // The provider's own deleter frees its descriptor as well as its data.
    assert(read_tensor(entry(0, -1)) == 32);
    assert(read_tensor(entry(1, -1)) == 64);
    assert(read_tensor(entry(2, -1)) == 1);
    assert(read_tensor(entry(3, -1)) == 0);
    puts("Metal DLPack passed native import, rejection and ownership");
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
        Producer resident = (Producer)dlsym(library, "example_resident_tensor");
        assert(resident);
        Reader read_tensor = (Reader)dlsym(library, "example_read_metal_tensor");
        assert(read_tensor);
        if (strcmp(argv[2], "verify") != 0) {
            if (strcmp(argv[2], "reject") == 0) {
                check_import(read_tensor, entry, true);
            }
            assert(!produce(entry, 0, -1));
            assert(!produce(resident, 0, -1));
            puts("Rejected unavailable Metal target, device or budget");
            return 0;
        }
        check_import(read_tensor, entry, false);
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
        // The snapshot and its mapped or copied backing have already gone
        // out of scope when the independent consumer submits its GPU work.
        assert(!produce(resident, 0, 47));
        const float columns[] = {1, 2, 3, 4, 5, 6};
        for (int mode = 0; mode <= 11; ++mode) {
            DLManagedTensorVersioned *tensor;
            @autoreleasepool {
                tensor = produce(resident, mode, mode == 0 || mode == 8 ? 48 : -1);
            }
            if ((mode >= 3 && mode <= 7 && mode != 5) || mode == 9) {
                assert(!tensor);
                continue;
            }
            if (!tensor) fprintf(stderr, "Missing tensor for mode %d\n", mode);
            if (mode == 1) {
                check(tensor, 3, 2, 64, true, column_major);
            } else if (mode == 5 || mode == 10) {
                const float tail[] = {2, 3, 5, 6};
                const float present[] = {1, 3, 4, 6};
                check(tensor, 2, 2, 32, true, mode == 5 ? tail : present);
            } else if (mode == 11) {
                check(tensor, 0, 2, 32, true, NULL);
            } else {
                check(tensor, mode == 2 ? 0 : 3, 2, 32, true, columns);
            }
            tensor->deleter(tensor);
        }
        double sparse[130];
        for (int i = 0; i < 65; ++i) {
            sparse[i] = i * 1024;
            sparse[i + 65] = -i * 1024;
        }
        for (int mode = 12; mode <= 13; ++mode) {
            DLManagedTensorVersioned *selected = produce(resident, mode, -1);
            if (!selected) fprintf(stderr, "Missing tensor for mode %d\n", mode);
            check(selected, 65, 2, 64, true, sparse);
            selected->deleter(selected);
        }
        assert(!produce(resident, 14, -1));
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
