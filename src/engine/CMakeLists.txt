# src/engine -- QR6 owns engine.cpp/session/speculation. Wave-1 placeholder until then.
qwr_auto_library(qwr_engine engine.cpp session.cpp speculation.cpp draft_policy.cpp
                 lookup_draft.cpp)
qwr_link_public(qwr_engine qwr_model Threads::Threads)
