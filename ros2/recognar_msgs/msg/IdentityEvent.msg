# A change in what the robot knows about an identity (see docs/modules/outputs.md).
string NEW_IDENTITY="new_identity"
string REAPPEARED="reappeared"
string UPDATED="updated"
string LOST="lost"
string ENROLLED_MATCH="enrolled_match"
string UNKNOWN_PRESENT="unknown_present"
string STATE_CHANGED="state_changed"

# header.stamp: event time; header.frame_id: frame of identity.world_position.
std_msgs/Header header
string type
Identity identity
