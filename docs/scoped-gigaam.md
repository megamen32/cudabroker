# Opt-in GigaAM job broker scope

This is a source-level boundary intended for a trusted MeshCompute job
supervisor. It is not installed, enabled, or a new listener on the existing
broker. The normal broker TCP listener is unchanged. The job itself cannot
allocate a profile, pick a broker URL or mount another profile's socket.

The supervisor allocates a fresh UUID for the job lifecycle and a private
directory it owns (0700). An explicitly launched foreground process is:

```sh
python -m cudabroker.scoped_gigaam \
  --private-dir <already-authorized-private-directory> \
  --profile-id <fresh-allocated-job-uuid> \
  --broker-port <existing-loopback-broker-port>
```

It may also construct `ScopedGigaAM(profile_uuid,
LoopbackBroker(existing_port))` and use the `serve_socket(private_dir, scope)`
context manager under equivalent supervisor lifecycle protection.
The foreground process exclusively creates a 0600 generation marker. It keeps
that marker after clean or unclean termination: an old directory or stale
socket cannot be silently reused. A fresh UUID and private directory are
required after trusted reconciliation; never remove stale markers to retry.
 The context supplies an explicitly managed HTTP-over-Unix
socket server at `private_dir/gigaam.sock`, mode 0600. It deliberately refuses
an existing file, a symlinked/non-private directory, or a replacement socket.
The supervisor controls the serving thread and its shutdown. Mount only the
specific socket into the isolated worker through an already authorized job
transport; the worker config selects its absolute mounted path with
`CUDABROKER_UNIX_SOCKET`. No host networking, broad directory mount, public
listener, Docker socket, or new ACL is required or authorized by this module.
If the existing runtime cannot arrange the private socket mount and identity,
the deployment remains blocked.

The existing MeshCore JobClass can mount exactly the assigned socket file,
rather than using host networking. In an already authorized worker generation
only, its operator-side job config would contain the equivalent of
`docker_args = ["--mount", "type=bind,source=<this-generation-socket>,target=/run/mesh-gigaam.sock,readonly"]`
and `env.CUDABROKER_UNIX_SOCKET = "/run/mesh-gigaam.sock"`. The mount is not
an access-control substitute; the facade enforces the scope. Do not configure
a shared static socket across slots or successor generations. The supervisor
must associate the one socket with this exact job instance (including a
unique fresh UUID for any replacement), and preserve broker reservations
until terminated/unknown predecessors are reconciled. Static JobClass
arguments alone do not provide lifecycle supervision.


The facade recognizes the worker's `whisper-gigaam-v3` model, maps it to the
dedicated fixed broker model `mesh-job-gigaam-v3` (not the legacy provider's
registration), and permits only acquire/cancel/heartbeat/release/evict_ack.
Acquisition has fixed 2000 MiB, priority 10, CPU capability false,
and zero broker-side wait. The broker evicts loaded idle models only when
needed by other work, while the job supervisor owns the job lifecycle.
The request schema rejects obsolete TTL fields. The host operator must verify the dedicated
model is reserved for this path and that its actual broker registration and
MeshCompute GPU budget agree. The worker must use its cancellable acquisition
path (zero broker-side wait) as the deployed GigaAM provider already does.

Client ID, worker ID and request ID are scoped to the allocated UUID rather
than trusted from requests. Only lease IDs actually returned to this profile
may be touched, released or acknowledged. Only one unresolved reservation is
allowed; before-acquire cancellation creates a local tombstone. A known queued
lease is polled through heartbeat, not another acquire: the upstream broker's
idempotency ledger is in memory and may disappear on restart. Malformed or
unknown broker responses and cancel not_found after any attempted acquisition
hold the reservation for reconciliation rather than admitting another request
or replaying an acquire with the same ID. Foreign eviction IDs are not returned. Request
ledger, HTTP JSON body and heartbeat VRAM reports are bounded. The route does
not expose model registration, status, or any management endpoint.

This is not an OS-enforced GPU-memory limit: an already isolated worker's
actual GPU allocation must still be controlled by the genuine broker and
MeshCompute admission. The source does not add permissions or create such
isolation. Closing the facade socket is not evidence that a GPU process
stopped. Confirm worker termination, reconcile any unknown or outstanding
leases with the trusted broker, and only then recycle the job. Never reuse a
profile UUID across unreconciled supervisor restarts. Do not force release an
active/unknown lease to speed up recovery. A scoped socket loss cannot grant a
new local/unmanaged lease; the client retains existing lease identity during
temporary loss, and the runtime must quarantine uncertain work.

The existing broker must remain inaccessible to untrusted jobs except through
their authorized scoped socket. A real deployment requires a separate
runtime integration test with two distinct job profiles, a verified broker
registration, actual GPU admission/idle removal and interruption/recovery.
