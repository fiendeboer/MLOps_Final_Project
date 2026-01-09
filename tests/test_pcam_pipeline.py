"""
PCAM Pipeline tests - minimal version for CI.
"""
import pytest

def test_pcam_import():
    """Test basic imports work."""
    from ml_core.data import PCAMDataset
    from ml_core.data.loader import get_dataloaders
    assert PCAMDataset is not None
    assert get_dataloaders is not None

def test_dummy():
    """Placeholder test that always passes."""
    assert True

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
