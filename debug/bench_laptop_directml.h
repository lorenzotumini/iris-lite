// Windows-only DirectML probe for an Intel integrated GPU.
using Microsoft::WRL::ComPtr;

static void check_hr(HRESULT result, const char *operation) {
    if (FAILED(result)) {
        std::fprintf(stderr, "%s failed (HRESULT 0x%08lx)\n", operation,
                     static_cast<unsigned long>(result));
        std::exit(1);
    }
}

struct DirectMLDevice {
    ComPtr<ID3D12Device> device;
    ComPtr<IDMLDevice> dml;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> commands;
    ComPtr<ID3D12Fence> fence;
    ComPtr<IDMLCommandRecorder> recorder;
    HANDLE event;
    UINT64 ticket = 0;

    DirectMLDevice() {
        ComPtr<IDXGIFactory1> factory;
        check_hr(CreateDXGIFactory1(IID_PPV_ARGS(&factory)), "DXGI factory");
        ComPtr<IDXGIAdapter1> adapter;
        bool found = false;
        for (UINT i = 0; factory->EnumAdapters1(i, &adapter) == S_OK; i++) {
            DXGI_ADAPTER_DESC1 desc{};
            check_hr(adapter->GetDesc1(&desc), "adapter description");
            if (desc.VendorId != 0x8086) continue;
            check_hr(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0,
                                      IID_PPV_ARGS(&device)), "Intel D3D12 device");
            D3D12_FEATURE_DATA_ARCHITECTURE arch{};
            check_hr(device->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE, &arch,
                                                 sizeof(arch)), "Intel device architecture");
            if (!arch.UMA) continue;
            std::fwprintf(stderr, L"%ls (Intel, unified memory)\n", desc.Description);
            found = true;
            break;
        }
        if (!found) {
            std::fprintf(stderr, "No Intel unified-memory GPU was found\n");
            std::exit(1);
        }
        check_hr(DMLCreateDevice(device.Get(), DML_CREATE_DEVICE_FLAG_NONE,
                                IID_PPV_ARGS(&dml)), "DirectML device");
        D3D12_COMMAND_QUEUE_DESC desc{};
        desc.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        check_hr(device->CreateCommandQueue(&desc, IID_PPV_ARGS(&queue)), "compute queue");
        check_hr(device->CreateCommandAllocator(desc.Type, IID_PPV_ARGS(&allocator)),
                 "command allocator");
        check_hr(device->CreateCommandList(0, desc.Type, allocator.Get(), nullptr,
                                          IID_PPV_ARGS(&commands)), "command list");
        check_hr(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "fence");
        check_hr(dml->CreateCommandRecorder(IID_PPV_ARGS(&recorder)), "DirectML recorder");
        event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!event) check_hr(HRESULT_FROM_WIN32(GetLastError()), "fence event");
    }

    ~DirectMLDevice() { CloseHandle(event); }

    ComPtr<ID3D12Resource> buffer(UINT64 bytes, D3D12_HEAP_TYPE type) {
        ComPtr<ID3D12Resource> result;
        if (!bytes) return result;
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = type;
        heap.CreationNodeMask = heap.VisibleNodeMask = 1;
        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        desc.Width = bytes;
        desc.Height = desc.DepthOrArraySize = desc.MipLevels = desc.SampleDesc.Count = 1;
        desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        if (type == D3D12_HEAP_TYPE_DEFAULT) desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        auto state = type == D3D12_HEAP_TYPE_UPLOAD ? D3D12_RESOURCE_STATE_GENERIC_READ :
                     type == D3D12_HEAP_TYPE_READBACK ? D3D12_RESOURCE_STATE_COPY_DEST :
                     D3D12_RESOURCE_STATE_COMMON;
        check_hr(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state,
                                                 nullptr, IID_PPV_ARGS(&result)), "tensor buffer");
        return result;
    }

    void finish() {
        check_hr(commands->Close(), "close command list");
        ID3D12CommandList *lists[] = {commands.Get()};
        queue->ExecuteCommandLists(1, lists);
        check_hr(queue->Signal(fence.Get(), ++ticket), "signal compute queue");
        check_hr(fence->SetEventOnCompletion(ticket, event), "wait for compute queue");
        if (WaitForSingleObject(event, 30000) != WAIT_OBJECT_0) {
            std::fprintf(stderr, "DirectML compute queue did not complete\n");
            std::exit(1);
        }
        check_hr(device->GetDeviceRemovedReason(), "D3D12 device");
        check_hr(allocator->Reset(), "reset command allocator");
        check_hr(commands->Reset(allocator.Get(), nullptr), "reset command list");
    }
};

struct MatrixTensor {
    UINT sizes[4];
    DML_BUFFER_TENSOR_DESC storage{};
    DML_TENSOR_DESC desc;

    MatrixTensor(UINT rows, UINT cols)
        : sizes{1, 1, rows, cols}, desc{DML_TENSOR_TYPE_BUFFER, &storage} {
        storage.DataType = DML_TENSOR_DATA_TYPE_FLOAT32;
        storage.DimensionCount = 4;
        storage.Sizes = sizes;
        storage.TotalTensorSizeInBytes = static_cast<UINT64>(rows) * cols * sizeof(float);
    }
};

static void benchmark_directml(const Shape &s, int repeats,
                               const std::vector<float> &input, std::vector<float> &output) {
    static DirectMLDevice dev;
    MatrixTensor a(s.rows, s.in), b(s.out, s.in), y(s.rows, s.out);
    DML_GEMM_OPERATOR_DESC gemm{};
    gemm.ATensor = &a.desc;
    gemm.BTensor = &b.desc;
    gemm.OutputTensor = &y.desc;
    gemm.TransB = DML_MATRIX_TRANSFORM_TRANSPOSE;
    gemm.Alpha = 1.0f;
    DML_OPERATOR_DESC op_desc{DML_OPERATOR_GEMM, &gemm};
    ComPtr<IDMLOperator> op;
    ComPtr<IDMLCompiledOperator> compiled;
    ComPtr<IDMLOperatorInitializer> initializer;
    check_hr(dev.dml->CreateOperator(&op_desc, IID_PPV_ARGS(&op)), "GEMM operator");
    check_hr(dev.dml->CompileOperator(op.Get(), DML_EXECUTION_FLAG_NONE,
                                    IID_PPV_ARGS(&compiled)), "compile GEMM");
    IDMLCompiledOperator *ops[] = {compiled.Get()};
    check_hr(dev.dml->CreateOperatorInitializer(1, ops, IID_PPV_ARGS(&initializer)),
             "GEMM initializer");
    auto init_props = initializer->GetBindingProperties();
    auto exec_props = compiled->GetBindingProperties();
    D3D12_DESCRIPTOR_HEAP_DESC heap_desc{};
    heap_desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    heap_desc.NumDescriptors = std::max({1u, init_props.RequiredDescriptorCount,
                                         exec_props.RequiredDescriptorCount});
    heap_desc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    ComPtr<ID3D12DescriptorHeap> heap;
    check_hr(dev.device->CreateDescriptorHeap(&heap_desc, IID_PPV_ARGS(&heap)), "descriptor heap");
    ID3D12DescriptorHeap *heaps[] = {heap.Get()};
    DML_BINDING_TABLE_DESC table_desc{initializer.Get(), heap->GetCPUDescriptorHandleForHeapStart(),
                                     heap->GetGPUDescriptorHandleForHeapStart(),
                                     heap_desc.NumDescriptors};
    ComPtr<IDMLBindingTable> table;
    check_hr(dev.dml->CreateBindingTable(&table_desc, IID_PPV_ARGS(&table)), "binding table");
    auto persistent = dev.buffer(exec_props.PersistentResourceSize, D3D12_HEAP_TYPE_DEFAULT);
    auto scratch = dev.buffer(std::max(init_props.TemporaryResourceSize,
                                       exec_props.TemporaryResourceSize), D3D12_HEAP_TYPE_DEFAULT);
    DML_BUFFER_BINDING p{persistent.Get(), 0, exec_props.PersistentResourceSize};
    DML_BINDING_DESC p_desc{p.Buffer ? DML_BINDING_TYPE_BUFFER : DML_BINDING_TYPE_NONE, &p};
    DML_BUFFER_BINDING t{scratch.Get(), 0, init_props.TemporaryResourceSize};
    DML_BINDING_DESC t_desc{DML_BINDING_TYPE_BUFFER, &t};
    if (init_props.TemporaryResourceSize) table->BindTemporaryResource(&t_desc);
    if (p.Buffer) table->BindOutputs(1, &p_desc);
    dev.commands->SetDescriptorHeaps(1, heaps);
    dev.recorder->RecordDispatch(dev.commands.Get(), initializer.Get(), table.Get());
    dev.finish();

    size_t w_count = static_cast<size_t>(s.out) * s.in;
    std::vector<uint16_t> weights(w_count);
    fill_weights(weights.data(), w_count);
    auto upload = [&](const MatrixTensor &matrix, auto write) {
        UINT64 bytes = matrix.storage.TotalTensorSizeInBytes;
        auto staging = dev.buffer(bytes, D3D12_HEAP_TYPE_UPLOAD);
        auto dest = dev.buffer(bytes, D3D12_HEAP_TYPE_DEFAULT);
        void *mapped;
        D3D12_RANGE no_reads{0, 0};
        check_hr(staging->Map(0, &no_reads, &mapped), "map upload");
        write(static_cast<float *>(mapped));
        staging->Unmap(0, nullptr);
        dev.commands->CopyBufferRegion(dest.Get(), 0, staging.Get(), 0, bytes);
        dev.finish();
        return dest;
    };
    auto a_buffer = upload(a, [&](float *mapped) {
        std::memcpy(mapped, input.data(), input.size() * sizeof(float));
    });
    auto b_buffer = upload(b, [&](float *mapped) {
        for (size_t i = 0; i < w_count; i++) mapped[i] = widen_bf16(weights[i]);
    });
    auto y_buffer = dev.buffer(y.storage.TotalTensorSizeInBytes, D3D12_HEAP_TYPE_DEFAULT);

    table_desc.Dispatchable = compiled.Get();
    check_hr(table->Reset(&table_desc), "reset binding table");
    t.SizeInBytes = exec_props.TemporaryResourceSize;
    if (t.SizeInBytes) table->BindTemporaryResource(&t_desc);
    if (p.Buffer) table->BindPersistentResource(&p_desc);
    DML_BUFFER_BINDING input_bindings[] = {
        {a_buffer.Get(), 0, a.storage.TotalTensorSizeInBytes},
        {b_buffer.Get(), 0, b.storage.TotalTensorSizeInBytes}
    };
    DML_BINDING_DESC inputs[] = {
        {DML_BINDING_TYPE_BUFFER, &input_bindings[0]},
        {DML_BINDING_TYPE_BUFFER, &input_bindings[1]},
        {DML_BINDING_TYPE_NONE, nullptr}
    };
    DML_BUFFER_BINDING output_binding{y_buffer.Get(), 0, y.storage.TotalTensorSizeInBytes};
    DML_BINDING_DESC output_desc{DML_BINDING_TYPE_BUFFER, &output_binding};
    table->BindInputs(3, inputs);
    table->BindOutputs(1, &output_desc);
    measure(s, "directml-intel-fp32-resident", repeats, [&] {
        dev.commands->SetDescriptorHeaps(1, heaps);
        dev.recorder->RecordDispatch(dev.commands.Get(), compiled.Get(), table.Get());
        dev.finish();
    });

    auto readback = dev.buffer(y.storage.TotalTensorSizeInBytes, D3D12_HEAP_TYPE_READBACK);
    dev.commands->CopyBufferRegion(readback.Get(), 0, y_buffer.Get(), 0,
                                   y.storage.TotalTensorSizeInBytes);
    dev.finish();
    void *mapped;
    check_hr(readback->Map(0, nullptr, &mapped), "map output");
    std::memcpy(output.data(), mapped, output.size() * sizeof(float));
    D3D12_RANGE no_writes{0, 0};
    readback->Unmap(0, &no_writes);
    verify(s, input, weights.data(), output);
}
