"use strict";
(function () {
  const root = document.documentElement;
  let saved;
  try { saved = localStorage.getItem("jiqi.theme"); } catch (_) {}
  root.dataset.theme = saved === "light" ? "light" : "dark";
  root.style.colorScheme = root.dataset.theme;
  document.addEventListener("DOMContentLoaded", function () {
    const button = document.getElementById("theme-toggle");
    if (!button) return;
    function update() {
      const light = root.dataset.theme === "light";
      button.textContent = light ? "☾ 深色" : "☀ 浅色";
      button.setAttribute("aria-label", light ? "切换到深色模式" : "切换到浅色模式");
      button.setAttribute("aria-pressed", String(light));
      button.title = light ? "切换到深色模式" : "切换到浅色模式";
    }
    button.addEventListener("click", function () {
      root.dataset.theme = root.dataset.theme === "light" ? "dark" : "light";
      root.style.colorScheme = root.dataset.theme;
      try { localStorage.setItem("jiqi.theme", root.dataset.theme); } catch (_) {}
      update();
    });
    update();
  });
})();
