from contextlib import contextmanager

import httpx

from app.contracts import Component, ErrorCode, ModuleError


@contextmanager
def http_boundary(component: Component):
    """Translate external HTTP and payload failures to the provider contract."""
    try:
        yield
    except httpx.TimeoutException as error:
        raise ModuleError(component, ErrorCode.TIMEOUT) from error
    except httpx.HTTPStatusError as error:
        code = (
            ErrorCode.ACCESS_DENIED if error.response.status_code in (401, 403)
            else ErrorCode.UNAVAILABLE
        )
        raise ModuleError(component, code) from error
    except httpx.RequestError as error:
        raise ModuleError(component, ErrorCode.UNAVAILABLE) from error
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as error:
        raise ModuleError(component, ErrorCode.INVALID_RESPONSE) from error
