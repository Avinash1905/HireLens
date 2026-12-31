"""Workspace-scoped RBAC access policy engine for HireLens recruiting workflows."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class WorkspaceRole(str, Enum):
    """Built-in workspace roles with scoped recruiting permissions."""

    VIEWER = "viewer"
    INTERVIEWER = "interviewer"
    RECRUITER = "recruiter"
    HIRING_MANAGER = "hiring_manager"
    AUDITOR = "auditor"
    ADMIN = "admin"


class Permission(str, Enum):
    """Fine-grained actions enforced across hiring resources."""

    CANDIDATE_READ = "candidate:read"
    CANDIDATE_WRITE = "candidate:write"
    CANDIDATE_EXPORT = "candidate:export"
    INTERVIEW_FEEDBACK = "interview:feedback"
    STAGE_TRANSITION = "stage:transition"
    OFFER_MANAGE = "offer:manage"
    FAIRNESS_AUDIT_READ = "fairness:read"
    FAIRNESS_AUDIT_RUN = "fairness:run"
    WEBHOOK_MANAGE = "webhook:manage"
    WORKSPACE_ADMIN = "workspace:admin"


DEFAULT_ROLE_PERMISSIONS: dict[WorkspaceRole, frozenset[Permission]] = {
    WorkspaceRole.VIEWER: frozenset({Permission.CANDIDATE_READ}),
    WorkspaceRole.INTERVIEWER: frozenset(
        {Permission.CANDIDATE_READ, Permission.INTERVIEW_FEEDBACK}
    ),
    WorkspaceRole.RECRUITER: frozenset(
        {
            Permission.CANDIDATE_READ,
            Permission.CANDIDATE_WRITE,
            Permission.INTERVIEW_FEEDBACK,
            Permission.STAGE_TRANSITION,
            Permission.FAIRNESS_AUDIT_READ,
        }
    ),
    WorkspaceRole.HIRING_MANAGER: frozenset(
        {
            Permission.CANDIDATE_READ,
            Permission.CANDIDATE_WRITE,
            Permission.INTERVIEW_FEEDBACK,
            Permission.STAGE_TRANSITION,
            Permission.OFFER_MANAGE,
            Permission.FAIRNESS_AUDIT_READ,
        }
    ),
    WorkspaceRole.AUDITOR: frozenset(
        {
            Permission.CANDIDATE_READ,
            Permission.CANDIDATE_EXPORT,
            Permission.FAIRNESS_AUDIT_READ,
            Permission.FAIRNESS_AUDIT_RUN,
        }
    ),
    WorkspaceRole.ADMIN: frozenset(Permission),
}


@dataclass(frozen=True)
class AccessGrant:
    """Role assignment binding a user to a workspace and optional job scope."""

    user_id: str
    workspace_id: str
    role: WorkspaceRole
    job_ids: frozenset[str] = field(default_factory=frozenset)
    denied_permissions: frozenset[Permission] = field(default_factory=frozenset)

    def applies_to(self, workspace_id: str, job_id: str | None = None) -> bool:
        """Return True when this grant matches the requested workspace and job."""
        if self.workspace_id != workspace_id:
            return False
        if not self.job_ids:
            return True
        return job_id is not None and job_id in self.job_ids


@dataclass(frozen=True)
class AccessDecision:
    """Result of an authorization evaluation with explanation."""

    allowed: bool
    user_id: str
    workspace_id: str
    permission: Permission
    reason: str
    job_id: str | None = None
    matched_role: WorkspaceRole | None = None


class PermissionDeniedError(PermissionError):
    """Raised when an authorization check fails under require()."""


class RBACPolicy:
    """Evaluates user permissions using role mappings, job scopes, and explicit denies."""

    def __init__(
        self,
        role_permissions: dict[WorkspaceRole, frozenset[Permission]] | None = None,
    ) -> None:
        self._role_permissions = dict(role_permissions or DEFAULT_ROLE_PERMISSIONS)
        self._grants: dict[str, list[AccessGrant]] = {}

    def grant(self, access: AccessGrant) -> None:
        """Attach a role grant to a user."""
        self._grants.setdefault(access.user_id, []).append(access)

    def revoke_workspace(self, user_id: str, workspace_id: str) -> int:
        """Remove all grants for a user in a given workspace; return count removed."""
        existing = self._grants.get(user_id, [])
        kept = [g for g in existing if g.workspace_id != workspace_id]
        removed = len(existing) - len(kept)
        if kept:
            self._grants[user_id] = kept
        else:
            self._grants.pop(user_id, None)
        return removed

    def effective_permissions(
        self,
        user_id: str,
        workspace_id: str,
        job_id: str | None = None,
    ) -> frozenset[Permission]:
        """Compute the resolved set of permissions after applying explicit denies."""
        allowed: set[Permission] = set()
        denied: set[Permission] = set()
        for grant in self._grants.get(user_id, ()):
            if grant.applies_to(workspace_id, job_id):
                allowed.update(self._role_permissions.get(grant.role, frozenset()))
                denied.update(grant.denied_permissions)
        return frozenset(allowed - denied)

    def check(
        self,
        user_id: str,
        workspace_id: str,
        permission: Permission,
        job_id: str | None = None,
    ) -> AccessDecision:
        """Evaluate whether user_id may perform permission in workspace/job scope."""
        matching = [
            g for g in self._grants.get(user_id, ()) if g.applies_to(workspace_id, job_id)
        ]
        if not matching:
            return AccessDecision(
                allowed=False,
                user_id=user_id,
                workspace_id=workspace_id,
                permission=permission,
                job_id=job_id,
                reason="No matching workspace or job grant.",
            )

        if any(permission in g.denied_permissions for g in matching):
            return AccessDecision(
                allowed=False,
                user_id=user_id,
                workspace_id=workspace_id,
                permission=permission,
                job_id=job_id,
                reason=f"Permission '{permission.value}' explicitly denied by grant override.",
            )

        for grant in matching:
            if permission in self._role_permissions.get(grant.role, frozenset()):
                return AccessDecision(
                    allowed=True,
                    user_id=user_id,
                    workspace_id=workspace_id,
                    permission=permission,
                    job_id=job_id,
                    matched_role=grant.role,
                    reason=f"Granted via role '{grant.role.value}'.",
                )

        return AccessDecision(
            allowed=False,
            user_id=user_id,
            workspace_id=workspace_id,
            permission=permission,
            job_id=job_id,
            reason=f"None of the matched roles include '{permission.value}'.",
        )

    def require(
        self,
        user_id: str,
        workspace_id: str,
        permission: Permission,
        job_id: str | None = None,
    ) -> AccessDecision:
        """Verify permission and raise PermissionDeniedError if access is denied."""
        decision = self.check(user_id, workspace_id, permission, job_id=job_id)
        if not decision.allowed:
            raise PermissionDeniedError(
                f"Access denied for '{user_id}' on '{permission.value}': {decision.reason}"
            )
        return decision
