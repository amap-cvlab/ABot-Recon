import pytest
import torch

from abot_recon.modeling.streaming.cpu_outputs import AsyncCPUOutputs


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("indices", [None, [], [0, 1, 4, 7, 12, 31, 32]])
@torch.inference_mode()
def test_async_cpu_outputs(indices):
    # Simulate graph replay into the same storage on a non-default stream.
    with torch.cuda.stream(torch.cuda.Stream()), AsyncCPUOutputs(33, indices) as sink:
        pose = torch.empty((1, 1, 4, 4), device="cuda")
        xyzw = torch.empty((1, 1, 64, 80, 4), device="cuda")
        for i in range(33):
            pred = {"camera_poses": pose.fill_(i)}
            if indices is None or i in indices:
                pred.update(points=xyzw.fill_(i)[..., :3], conf=None)
            sink.append(pred)
        pose.zero_()
        xyzw.zero_()
        result = sink.finish()
        assert all(v is None or (v.device.type == "cpu" and not v.is_pinned())
                   for v in result.values())
        assert all(buf.is_pinned() for slot in sink.slots for buf in slot.values())
        torch.testing.assert_close(
            result["camera_poses"][0, :, 0, 0], torch.arange(33, dtype=pose.dtype)
        )
        if indices == []:
            assert set(result) == {"camera_poses"}
        else:
            expected = torch.tensor(range(33) if indices is None else indices, dtype=xyzw.dtype)
            points = result["points"]
            assert result["conf"] is None
            torch.testing.assert_close(points, expected.view(1, -1, 1, 1, 1).expand_as(points))
