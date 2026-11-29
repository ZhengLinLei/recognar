# One detection resolved to a persistent Recognar identity.
# Mirrors recognar.core.types.IdentityObservation (see src/recognar/outputs/ros_convert.py).

string gid                  # persistent global id, e.g. "per-0190..." or "lmk-0190..."
string cls                  # detector class name
string domain               # "person" | "pet" | "object"
string mobility             # "static" | "semi_static" | "dynamic"
string camera_id
int64 track_id              # short-term tracker id, -1 when unknown
string label                # name given at enrolment, "" when none
float32 confidence          # confidence in the identity assignment, 0..1
float32[4] bbox_xyxy        # [x1, y1, x2, y2] pixels in the camera image

builtin_interfaces/Time stamp       # time of this observation (robot clock)
builtin_interfaces/Time first_seen
builtin_interfaces/Time last_seen

bool is_new                 # first time this identity was ever observed
bool is_enrolled            # identity enrolled by the client

bool has_world_position
geometry_msgs/Point world_position  # metres, in header.frame_id of the containing message

string state                # landmark lifecycle "active" | "not_seen" | "gone", "" for dynamic

# Per-cue scores behind the decision, e.g. face=0.71, spatial=0.9 (parallel arrays).
string[] evidence_keys
float32[] evidence_values
