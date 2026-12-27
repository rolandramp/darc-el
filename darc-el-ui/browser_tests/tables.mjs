// Reads and works the paging controls and Columns menu of a table, known by its name in the page
// (data-pages, data-columns). `page` is a tab of harness.mjs.
export const pagerText = (page, name) =>
    page.run((id) => document.querySelector(`#${id} .note`)?.textContent, `${name}-pager`);
export const canStep = (page, name) => page.run((id) =>
    Array.from(document.querySelectorAll(`#${id} button`)).map((button) => !button.disabled), `${name}-pager`);
export const next = (page, name) => page.click(`#${name}-pager [data-page-step="1"]`);
export const previous = (page, name) => page.click(`#${name}-pager [data-page-step="-1"]`);
export const pageSize = (page, name, size) => page.run((id, value) => {
    const select = document.querySelector(`#${id} select`);
    select.value = value;
    select.dispatchEvent(new Event("change", { bubbles: true }));
}, `${name}-pager`, size);
export const shownColumns = (page, name) => page.run((table) =>
    Array.from(document.querySelectorAll(`table[data-columns="${table}"] thead th`))
        .filter((header) => header.offsetParent).map((header) => header.textContent.trim()), name);
export const menu = (name) => `[data-columns-menu="${name}"]`;
export const toggle = (page, name, column) => page.click(`${menu(name)} input[value="${column}"]`);
