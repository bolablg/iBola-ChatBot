"""
Rate limiting service for API protection.
"""

import math
import os
import sys
import time
from collections import defaultdict, deque
from typing import Any, Dict, Tuple

# Add project root to path for imports
sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

try:
    from cachetools import TTLCache

    CACHE_AVAILABLE = True
except ImportError:
    CACHE_AVAILABLE = False


class RateLimiter:
    """Advanced rate limiting with multiple strategies."""

    def __init__(self):
        # Check if rate limiting is disabled (useful for testing)
        self.disabled = os.getenv("DISABLE_RATE_LIMITING", "false").lower() == "true"

        # Rate limit configurations
        self.global_limits = {
            "requests_per_minute": 60,
            "requests_per_hour": 1000,
            "burst_limit": 10,
        }

        self.endpoint_limits = {
            "/chat": {"per_minute": 30, "per_hour": 500},
            "/welcome": {"per_minute": 10, "per_hour": 100},
            "/health": {"per_minute": 60, "per_hour": 1000},
            "/session": {"per_minute": 20, "per_hour": 200},
        }

        # Sliding window storage
        self.request_windows: Dict[str, deque] = defaultdict(deque)

        # Block list for abusive clients
        self.blocked_clients: Dict[str, float] = {}

        # Cache for faster lookups
        if CACHE_AVAILABLE:
            self.cache = TTLCache(maxsize=10000, ttl=3600)  # 1 hour TTL
        else:
            self.cache = None

    def _get_client_key(self, client_ip: str, endpoint: str) -> str:
        """Generate a unique key for rate limiting."""
        return f"{client_ip}:{endpoint}"

    def _get_global_key(self, client_ip: str) -> str:
        """Generate a global key for rate limiting."""
        return f"global:{client_ip}"

    def _cleanup_old_requests(
        self, client_key: str, window_seconds: int, current_time: float = None
    ):
        """Clean up requests outside the time window."""
        if current_time is None:
            current_time = time.time()
        window = self.request_windows[client_key]

        # Remove requests outside the time window
        while window and current_time - window[0] >= window_seconds:
            window.popleft()

    def _is_blocked(self, client_ip: str) -> bool:
        """Check if client is currently blocked."""
        if client_ip in self.blocked_clients:
            block_expiry = self.blocked_clients[client_ip]
            if time.time() < block_expiry:
                return True
            else:
                # Block expired, remove from block list
                del self.blocked_clients[client_ip]
        return False

    def _block_client(self, client_ip: str, duration_seconds: int = 300):
        """Block a client for a specified duration."""
        self.blocked_clients[client_ip] = time.time() + duration_seconds

    async def check_rate_limit(
        self, client_ip: str, endpoint: str
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Check if request is within rate limits.

        Returns:
            Tuple[bool, Dict]: (allowed, metadata)
        """
        # Skip rate limiting if disabled (useful for testing)
        if self.disabled:
            return True, {
                "rate_limited": False,
                "remaining_requests": 999,
                "reset_time": int(time.time()) + 3600,
                "disabled": True,
            }

        if self._is_blocked(client_ip):
            return False, {
                "blocked": True,
                "reason": "client_blocked",
                "retry_after": max(
                    1, math.ceil(self.blocked_clients[client_ip] - time.time())
                ),
            }

        current_time = time.time()
        client_key = self._get_client_key(client_ip, endpoint)
        global_key = self._get_global_key(client_ip)

        # Get endpoint-specific limits
        endpoint_config = self.endpoint_limits.get(
            endpoint, self.endpoint_limits.get("/chat", {})
        )
        global_config = self.global_limits

        # Check endpoint limits
        endpoint_allowed, endpoint_info = self._check_endpoint_limit(
            client_key, endpoint_config, current_time
        )

        # Check global limits
        global_allowed, global_info = self._check_global_limit(
            global_key, global_config, current_time
        )

        # Record the request if allowed
        if endpoint_allowed and global_allowed:
            self.request_windows[client_key].append(current_time)
            self.request_windows[f"{client_key}_hour"].append(current_time)
            self.request_windows[global_key].append(current_time)
            self.request_windows[f"{global_key}_hour"].append(current_time)
            self.request_windows[f"{global_key}_burst"].append(current_time)

            return True, {
                "endpoint_requests": endpoint_info["current_requests"],
                "global_requests": global_info["current_requests"],
                "endpoint_limit": endpoint_config.get("per_minute", 30),
                "global_limit": global_config["requests_per_minute"],
            }

        # Determine the most restrictive limit
        if not endpoint_allowed and (
            global_allowed or endpoint_info["retry_after"] >= global_info["retry_after"]
        ):
            return False, {
                "blocked": False,
                "reason": "endpoint_limit_exceeded",
                "retry_after": endpoint_info.get("retry_after", 60),
                "limit": endpoint_info.get(
                    "limit", endpoint_config.get("per_minute", 30)
                ),
            }

        if not global_allowed:
            return False, {
                "blocked": False,
                "reason": "global_limit_exceeded",
                "retry_after": global_info.get("retry_after", 60),
                "limit": global_info.get("limit", global_config["requests_per_minute"]),
            }

        return False, {"reason": "unknown_limit_exceeded"}

    def _check_endpoint_limit(
        self, client_key: str, config: Dict, current_time: float
    ) -> Tuple[bool, Dict]:
        """Check endpoint-specific rate limits."""
        return self._check_windows(
            (
                (client_key, 60, config.get("per_minute", 30)),
                (f"{client_key}_hour", 3600, config.get("per_hour", 500)),
            ),
            current_time,
        )

    def _check_global_limit(
        self, global_key: str, config: Dict, current_time: float
    ) -> Tuple[bool, Dict]:
        """Check all global windows and report the longest exhausted quota."""
        return self._check_windows(
            (
                (global_key, 60, config["requests_per_minute"]),
                (f"{global_key}_hour", 3600, config["requests_per_hour"]),
                (f"{global_key}_burst", 10, config["burst_limit"]),
            ),
            current_time,
        )

    def _check_windows(self, limits, current_time: float) -> Tuple[bool, Dict]:
        """Reject until every exhausted window can admit another request."""
        exhausted = []
        for key, seconds, limit in limits:
            self._cleanup_old_requests(key, seconds, current_time)
            window = self.request_windows[key]
            if len(window) >= limit:
                exhausted.append(
                    {
                        "limit": limit,
                        "retry_after": max(
                            1, math.ceil(seconds - (current_time - window[0]))
                        ),
                        "current_requests": len(window),
                    }
                )
        if exhausted:
            return False, max(exhausted, key=lambda item: item["retry_after"])
        return True, {"current_requests": len(self.request_windows[limits[0][0]])}

    def get_client_stats(self, client_ip: str) -> Dict[str, Any]:
        """Get rate limiting statistics for a client."""
        stats = {
            "client_ip": client_ip,
            "blocked": self._is_blocked(client_ip),
            "endpoints": {},
        }

        if stats["blocked"]:
            stats["block_expires"] = self.blocked_clients[client_ip]

        # Get stats for each endpoint
        for endpoint in self.endpoint_limits.keys():
            client_key = self._get_client_key(client_ip, endpoint)
            window = self.request_windows[client_key]
            stats["endpoints"][endpoint] = {
                "current_requests": len(window),
                "limit_per_minute": self.endpoint_limits[endpoint]["per_minute"],
            }

        return stats

    def reset_client(self, client_ip: str):
        """Reset all rate limits for a client."""
        # Remove from block list
        if client_ip in self.blocked_clients:
            del self.blocked_clients[client_ip]

        # Clear all request windows for this client
        keys_to_remove = []
        for key in self.request_windows:
            if client_ip in key:
                keys_to_remove.append(key)

        for key in keys_to_remove:
            del self.request_windows[key]

    def get_global_stats(self) -> Dict[str, Any]:
        """Get global rate limiting statistics."""
        total_requests = sum(len(window) for window in self.request_windows.values())
        blocked_clients = len(self.blocked_clients)

        return {
            "total_request_windows": len(self.request_windows),
            "total_requests_tracked": total_requests,
            "blocked_clients": blocked_clients,
            "endpoint_limits": self.endpoint_limits,
            "global_limits": self.global_limits,
        }


# Global rate limiter instance
rate_limiter = RateLimiter()
