# Test IOC Safety — Mandatory Port Isolation for EPICS

> **Read this in full before starting, stopping, or configuring any test IOC.**
>
> A test IOC (Input/Output Controller) runs on a machine that may be on the same network as a real accelerator's Channel Access infrastructure. A misconfigured test IOC will contaminate the production CA namespace, and in the worst case, interfere with machine operations. The rules below are not optional.

For control systems other than EPICS (DOOCS, TANGO, etc.), the equivalent test-harness patterns are out of scope for this skill.

If this project does not run a test IOC, refuse any test-IOC action rather than improvising one.

---
