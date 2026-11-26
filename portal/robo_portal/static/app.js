// Tiny progressive enhancement (pages work without it): fill the job spec from the chosen template.
(function () {
  var sel = document.getElementById("job-template");
  var data = document.getElementById("job-templates");
  if (!sel || !data) return;
  var tpls = JSON.parse(data.textContent);
  sel.addEventListener("change", function () {
    var t = tpls[sel.value];
    if (!t) return;
    document.getElementById("job-kind").value = t.kind;
    document.getElementById("job-spec").value = JSON.stringify(t.spec, null, 2);
  });
})();
