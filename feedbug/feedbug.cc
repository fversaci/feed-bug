// Copyright 2025
// Minimal DALI InputOperator that forwards feed_input data to ws.Output<CPUBackend>(0).
// This mirrors ExternalSource<CPUBackend>::RunImpl and triggers the device-order leak
// in executor2 when the pipeline is CPU-only (device_id=None).

#include <vector>
#include <string>
#include <utility>
#include "dali/pipeline/operator/builtin/input_operator.h"
#include "dali/operators/reader/reader_op.h"

class FeedBug : public dali::InputOperator<dali::CPUBackend> {
 public:
  explicit FeedBug(const dali::OpSpec &spec)
      : dali::InputOperator<dali::CPUBackend>(spec),
        batch_size_(spec.GetArgument<int>("max_batch_size")) {}

  FeedBug(const FeedBug &) = delete;
  FeedBug &operator=(const FeedBug &) = delete;
  FeedBug(FeedBug &&) = delete;
  FeedBug &operator=(FeedBug &&) = delete;

  ~FeedBug() override = default;

  void Run(dali::Workspace &ws) override {
    RunImpl(ws);
    ws.GetThreadPool().WaitForWork();
  }

  int NextBatchSize() override { return batch_size_; }

  void Advance() override {}

  const dali::TensorLayout &in_layout() const override { return in_layout_; }

  int in_ndim() const override { return 1; }

  dali::DALIDataType in_dtype() const override {
    return dali::DALIDataType::DALI_UINT64;
  }

 protected:
  bool SetupImpl(std::vector<dali::OutputDesc> &output_desc,
                 const dali::Workspace &ws) override;
  void RunImpl(dali::Workspace &ws) override;

 private:
  int batch_size_;
  std::optional<std::string> data_id_ = std::nullopt;
  dali::TensorLayout in_layout_ = "B";
};

bool FeedBug::SetupImpl(std::vector<dali::OutputDesc> &output_desc,
                        const dali::Workspace &ws) {
  HandleDataAvailability();
  output_desc.resize(1);
  output_desc[0].shape = PeekCurrentData().shape();
  output_desc[0].type = PeekCurrentData().type();
  return false;
}

void FeedBug::RunImpl(dali::Workspace &ws) {
  // ForwardCurrentData with ws.Output<CPUBackend>(0) -- mirrors ExternalSource CPU path.
  // This is what triggers the device-order leak in executor2:
  //   1. executor2 assigns a CUDA stream to this CPU operator's workspace output
  //   2. The pinned workspace TensorList gets set_order(device_stream)
  //   3. ForwardCurrentData swaps this device-ordered TL into tl_data_
  //   4. Next feed_input calls GetEmptyOutputBatch -> set_order(host) on recycled item
  //   5. host.wait(device) is called in Buffer::set_order_impl -> cudaGetDevice() crashes
  auto &output = ws.Output<dali::CPUBackend>(0);
  auto &thread_pool = ws.GetThreadPool();
  this->ForwardCurrentData(output, data_id_, thread_pool);
  SetDepletedOperatorTrace(ws, !HasDataInQueue());
}

// Register the operator
DALI_REGISTER_OPERATOR(feed_bug, FeedBug, dali::CPU);

DALI_SCHEMA(feed_bug)
    .DocStr("Minimal InputOperator that forwards feed_input to ws.Output<CPUBackend>(0)")
    .NumInput(0)
    .NumOutput(1)
    .AddParent("InputOperatorBase");