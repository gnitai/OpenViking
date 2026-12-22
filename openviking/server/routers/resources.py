# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Resource endpoints for OpenViking HTTP Server."""

from typing import Any, Optional

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from pydantic import BaseModel, ConfigDict, model_validator

from openviking.core.path_variables import resolve_path_variables
from openviking.server.dependencies import ensure_project_ready, get_service
from openviking.server.identity import AccountNamespacePolicy, RequestContext, Role
from openviking.server.local_input_guard import require_remote_resource_source
from openviking.server.responses import response_from_result
from openviking.server.telemetry import run_operation
from openviking.server.temp_upload_store import TempUploadStore
from openviking.server.upload_token_store import UploadTokenError, upload_token_store
from openviking.telemetry import TelemetryRequest
from openviking_cli.exceptions import InvalidArgumentError
from openviking_cli.session.user_id import UserIdentifier

router = APIRouter(prefix="/api/v1", tags=["resources"])


class AddResourceRequest(BaseModel):
    """Request model for add_resource.

    Attributes:
        path: Remote resource source such as an HTTP(S) URL or repository URL.
            Either path or temp_file_id must be provided.
        temp_file_id: Temporary upload id returned by /api/v1/resources/temp_upload.
            Either path or temp_file_id must be provided.
        to: Target URI for the resource (e.g., "wfs://resources/my_resource").
            If not specified, an auto-generated URI will be used.
        parent: Parent URI under which the resource will be stored.
            Cannot be used together with 'to'.
        create_parent: Whether to automatically create the parent directory if it doesn't exist.
            Default is False.
        ref: Git branch name or commit SHA to fetch when ``path`` is a repository URL.
            Passed out-of-band (rather than encoded in the URL) so provider URL forms
            that the ref parser can't read — e.g. Bitbucket's ``/src/<ref>`` or a branch
            name containing slashes — still resolve. Ignored for non-git sources.
        reason: Reason for adding the resource. Used for documentation and monitoring.
        instruction: Processing instruction for semantic extraction.
            Provides hints for how the resource should be processed.
        wait: Whether to wait for semantic extraction and vectorization to complete.
            Default is False (async processing).
        timeout: Timeout in seconds when wait=True. None means no timeout.
        strict: Whether to use strict mode for processing. Default is True.
        ignore_dirs: Comma-separated list of directory names to ignore during parsing.
        include: Glob pattern for files to include during parsing.
        exclude: Glob pattern for files to exclude during parsing.
        directly_upload_media: Whether to directly upload media files. Default is True.
        preserve_structure: Whether to preserve directory structure when adding directories.
        verbatim_documents: Whether to store text/markdown documents verbatim (as plain
            files) instead of parsing them into section directories. Default is False.
            Use for uploaded-file ingestion that must mirror the user's files exactly.
        watch_interval: Watch interval in minutes for automatic resource monitoring.
            - watch_interval > 0: Creates or updates a watch task. The resource will be
              automatically re-processed at the specified interval.
            - watch_interval = 0: No watch task is created. If a watch task exists for
              this resource, it will be cancelled (deactivated).
            - watch_interval < 0: Same as watch_interval = 0, cancels any existing watch task.
            Default is 0 (no monitoring).

            Note: If the target URI already has an active watch task, a ConflictError will be
            raised. You must first cancel the existing watch (set watch_interval <= 0) before
            creating a new one.
    """

    model_config = ConfigDict(extra="forbid")

    path: Optional[str] = None
    temp_file_id: Optional[str] = None
    to: Optional[str] = None
    parent: Optional[str] = None
    create_parent: bool = False
    ref: Optional[str] = None
    reason: str = ""
    instruction: str = ""
    wait: bool = False
    timeout: Optional[float] = None
    strict: bool = False
    source_name: Optional[str] = None
    ignore_dirs: Optional[str] = None
    include: Optional[str] = None
    exclude: Optional[str] = None
    directly_upload_media: bool = True
    preserve_structure: Optional[bool] = None
    verbatim_documents: bool = False
    telemetry: TelemetryRequest = False
    watch_interval: float = 0

    @model_validator(mode="after")
    def check_path_or_temp_file_id(self):
        if not self.path and not self.temp_file_id:
            raise ValueError("Either 'path' or 'temp_file_id' must be provided")
        return self


class AddSkillRequest(BaseModel):
    """Request model for add_skill.

    Attributes:
        data: Inline skill content or structured skill data. HTTP requests do not treat
            string values as host filesystem paths.
        temp_file_id: Temporary upload id returned by /api/v1/resources/temp_upload.
        wait: Whether to wait for skill processing to complete.
        timeout: Timeout in seconds when wait=True.
        extract_privacy: Whether to move private values found in the skill content into
            the skill's privacy config, leaving placeholders. Default is True.
    """

    model_config = ConfigDict(extra="forbid")

    data: Any = None
    temp_file_id: Optional[str] = None
    wait: bool = False
    timeout: Optional[float] = None
    extract_privacy: bool = True
    telemetry: TelemetryRequest = False

    @model_validator(mode="after")
    def check_data_or_temp_file_id(self):
        if self.data is None and not self.temp_file_id:
            raise ValueError("Either 'data' or 'temp_file_id' must be provided")
        return self


@router.post("/resources/temp_upload")
async def temp_upload(
    request: Request,
    file: UploadFile = File(...),
    telemetry: bool = Form(False),
    upload_mode: str = Form("local"),
    _ctx: RequestContext = Depends(ensure_project_ready),
):
    """Upload a temporary file for add_resource or import_ovpack."""

    async def _upload() -> dict[str, str]:
        store = TempUploadStore.build(request.app.state.config)
        temp_file_id = await store.save_upload(file, upload_mode, _ctx)
        return {"temp_file_id": temp_file_id}

    execution = await run_operation(
        operation="resources.temp_upload",
        telemetry=telemetry,
        fn=_upload,
    )
    return response_from_result(execution.result, telemetry=execution.telemetry)


@router.post("/resources/temp_upload_signed")
async def temp_upload_signed(
    request: Request,
    file: UploadFile = File(...),
    token: str = Query(..., min_length=1),
    upload_mode: str = Query("local"),
):
    """Upload via short-lived signed token. Used by the MCP progressive-upload flow.

    No identity headers required — the token (issued by ``add_resource`` MCP for local-file
    paths) carries the bound (account_id, user_id, agent_id). The token is consumed on first
    use; subsequent attempts return 401. The server mints the ``temp_file_id`` at write time
    and returns it in the response body; the agent then calls ``add_resource`` with that id.

    Persistence flows through :class:`TempUploadStore`, so the same local/shared upload modes
    and size limit (``temp_upload.shared_max_size_bytes``) as the auth'd ``/temp_upload`` route
    apply here too.
    """
    try:
        account_id, user_id, agent_id = upload_token_store.consume(token)
    except UploadTokenError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc

    try:
        ctx = RequestContext(
            user=UserIdentifier(account_id, user_id, agent_id),
            role=Role.USER,
            namespace_policy=AccountNamespacePolicy(),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"invalid identity in token: {exc}") from exc

    store = TempUploadStore.build(request.app.state.config)
    try:
        temp_file_id = await store.save_upload(file, upload_mode, ctx)
    except InvalidArgumentError as exc:
        # save_upload raises InvalidArgumentError for both bad mode and oversize.
        # Map oversize specifically to 413; the rest stay 400.
        msg = str(exc)
        status = 413 if "exceeds size limit" in msg else 400
        raise HTTPException(status_code=status, detail=msg) from exc

    return {"temp_file_id": temp_file_id}


@router.post("/resources")
async def add_resource(
    http_request: Request,
    request: AddResourceRequest,
    _ctx: RequestContext = Depends(ensure_project_ready),
    x_git_token: Optional[str] = Header(None, alias="X-OpenViking-Git-Token"),
    x_callback_url: Optional[str] = Header(None, alias="X-OpenViking-Callback-Url"),
    x_callback_token: Optional[str] = Header(None, alias="X-OpenViking-Callback-Token"),
):
    """Add resource to OpenViking.

    A private Git repository can be ingested by passing a transient per-request
    access token (OAuth token or PAT) in the ``X-OpenViking-Git-Token`` header. The
    token is used only for this fetch and is never persisted or logged. It is sent
    as a header (not in the JSON body) to keep it off request-body logging surfaces.

    A completion callback can be registered per request via the
    ``X-OpenViking-Callback-Url`` and ``X-OpenViking-Callback-Token`` headers: when
    the ingestion task completes or fails, OpenViking POSTs the task status to the
    URL, authenticated with the token. The token is never logged.
    """
    service = get_service()
    if request.to and request.parent:
        raise InvalidArgumentError("Cannot specify both 'to' and 'parent' at the same time.")

    path = request.path
    allow_local_path_resolution = False
    original_filename = None
    resolved = None
    if request.temp_file_id:
        store = TempUploadStore.build(http_request.app.state.config)
        resolved = await store.resolve_for_consume(request.temp_file_id, _ctx)
        path = resolved.local_path
        original_filename = resolved.original_filename
        allow_local_path_resolution = True
    elif path is not None:
        path = require_remote_resource_source(path)
    if path is None:
        raise InvalidArgumentError("Either 'path' or 'temp_file_id' must be provided.")

    # Use original_filename from upload if source_name not explicitly provided
    source_name = request.source_name
    if source_name is None and original_filename is not None:
        source_name = original_filename

    kwargs = {
        "strict": request.strict,
        "source_name": source_name,
        "ignore_dirs": request.ignore_dirs,
        "include": request.include,
        "exclude": request.exclude,
        "directly_upload_media": request.directly_upload_media,
        "verbatim_documents": request.verbatim_documents,
        "watch_interval": request.watch_interval,
        "create_parent": request.create_parent,
    }
    if request.preserve_structure is not None:
        kwargs["preserve_structure"] = request.preserve_structure
    # Threads through to GitAccessor.access (kwargs.get("ref")) for repo sources.
    if request.ref:
        kwargs["ref"] = request.ref

    # Resolve path variables before passing to service
    to = resolve_path_variables(request.to) if request.to else None
    parent = resolve_path_variables(request.parent) if request.parent else None

    store = TempUploadStore.build(http_request.app.state.config) if resolved else None

    async def _add() -> dict[str, Any]:
        try:
            result = await service.resources.add_resource(
                path=path,
                ctx=_ctx,
                to=to,
                parent=parent,
                reason=request.reason,
                instruction=request.instruction,
                wait=request.wait,
                timeout=request.timeout,
                allow_local_path_resolution=allow_local_path_resolution,
                enforce_public_remote_targets=True,
                git_auth_token=x_git_token,
                callback_url=x_callback_url,
                callback_token=x_callback_token,
                **kwargs,
            )
        except Exception:
            if resolved and store:
                await store.mark_failed(resolved, _ctx)
            raise
        else:
            if resolved and store:
                await store.mark_consumed(resolved, _ctx)
            return result
        finally:
            if resolved:
                await resolved.cleanup()

    execution = await run_operation(
        operation="resources.add_resource",
        telemetry=request.telemetry,
        fn=_add,
    )
    return response_from_result(execution.result, telemetry=execution.telemetry)


@router.post("/skills")
async def add_skill(
    http_request: Request,
    request: AddSkillRequest,
    _ctx: RequestContext = Depends(ensure_project_ready),
):
    """Add skill to OpenViking."""
    service = get_service()
    data = request.data
    allow_local_path_resolution = False
    resolved = None
    if request.temp_file_id:
        store = TempUploadStore.build(http_request.app.state.config)
        resolved = await store.resolve_for_consume(request.temp_file_id, _ctx)
        data = resolved.local_path
        allow_local_path_resolution = True

    store = TempUploadStore.build(http_request.app.state.config) if resolved else None

    async def _add() -> dict[str, Any]:
        try:
            result = await service.resources.add_skill(
                data=data,
                ctx=_ctx,
                wait=request.wait,
                timeout=request.timeout,
                allow_local_path_resolution=allow_local_path_resolution,
                extract_privacy=request.extract_privacy,
            )
        except Exception:
            if resolved and store:
                await store.mark_failed(resolved, _ctx)
            raise
        else:
            if resolved and store:
                await store.mark_consumed(resolved, _ctx)
            return result
        finally:
            if resolved:
                await resolved.cleanup()

    execution = await run_operation(
        operation="resources.add_skill",
        telemetry=request.telemetry,
        fn=_add,
    )
    return response_from_result(execution.result, telemetry=execution.telemetry)
