# Roadmap

Recognar 0.1.0 covers stages E0–E5 (see README "Status"). What is left, by what it needs.

## Needs hardware
- **Field test on a robot camera.** Record real missions (people, pets, landmarks) and
  re-measure: the face / pet numbers so far come from dataset crops.
- **Jetson.** Build the YOLO TensorRT engine on the device, run ONNX models with the
  TensorRT provider, `recognar run --realtime --profile`; follow docs/DEPLOYMENT.md §4.
- **ROS 2 node on ROS.** The node and messages exist but have never run on a ROS install
  (a ROS 2 Docker image would do for a first check).

## Needs data or weights
- **Body / clothing re-ID.** OSNet weights are research-only (Google Drive); find a
  commercially usable model or train one. Until then people are recognised by face only.
- **Fire / smoke detector.** Train a YOLO on a licensed fire dataset; lifecycle and
  geometry are already tested with a scripted detector.
- **Whole-body dog measurement.** MPDD (CC BY 4.0) must be downloaded by hand; DogFaceNet
  covers faces only.

## Could be coded now
- Body-part colour descriptor (torso / legs) as a weak clothing cue without a model.
- CI workflow running `make check` once the repository has a remote.
- Decide undecided tracks at end of stream (`Recognar.finish`), as `decide_on_loss` does
  for tracks that leave mid-run.
