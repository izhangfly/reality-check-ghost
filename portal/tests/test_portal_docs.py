from conftest import auth

MD = """# The plan

Intro with `code` and <script>alert(1)</script> raw html.

## Gates

| Gate | Time |
|---|---|
| G0 | Sat 14:00 |

```python
print("hi")
```
"""


def test_push_and_render_doc(client, web):
    r = client.put("/api/docs/plan", json={"markdown": MD}, headers=auth())
    assert r.status_code == 200 and r.json()["title"] == "The plan" and r.json()["version"] == 1
    page = web.get("/docs/plan").text
    assert "<table>" in page and "<td>G0</td>" in page
    assert '<code class="language-python">' in page
    assert "<script>alert(1)</script>" not in page and "&lt;script&gt;" in page
    assert 'id="gates"' in page and 'href="#gates"' in page
    # raw text body also works; unchanged push does not bump the version
    r = client.put("/api/docs/plan", content=MD + "\nmore\n", headers={**auth(), "Content-Type": "text/markdown"})
    assert r.json()["version"] == 2
    r = client.put("/api/docs/plan", content=MD + "\nmore\n", headers={**auth(), "Content-Type": "text/markdown"})
    assert r.json().get("unchanged") is True and r.json()["version"] == 2
    assert client.get("/api/docs/plan", headers=auth()).json()["markdown"].endswith("more\n")
    assert web.get("/docs/plan/raw").text.startswith("# The plan")
    assert client.put("/api/docs/Bad Name", json={"markdown": "x"}, headers=auth()).status_code in (404, 422)
    assert web.get("/plan", follow_redirects=False).headers["location"] == "/docs/plan"
