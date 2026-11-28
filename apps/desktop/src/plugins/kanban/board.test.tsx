import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

// Test harness supplies the host's locale registration, as plugin loading does.
// eslint-disable-next-line no-restricted-imports
import { registerPluginLocales } from '@/i18n/plugin-i18n'

import type * as KanbanApi from './api'
import { cardPreview, KanbanBoardPage, matchesQuickFilter } from './board'
import { en, KANBAN_LOCALES } from './i18n'
import type { KanbanBoard, KanbanTask } from './types'

// The literal the card ships with: an explicit placeholder, never a blank line.
const PLACEHOLDER = 'No summary yet'

const task = (over: Partial<KanbanTask>): KanbanTask => ({
  id: 't_card',
  title: 'A card',
  status: 'ready',
  ...over
})

const board: KanbanBoard = {
  columns: [
    {
      name: 'ready',
      tasks: [
        task({
          id: 't_summary',
          title: 'Card with summary',
          assignee: 'writer',
          latest_summary: 'Shipped the preview fix',
          body: 'BODYONLY-SUMMARYCARD'
        }),
        task({
          id: 't_no_summary',
          title: 'Card without summary',
          assignee: 'builder',
          latest_summary: null,
          body: 'BODYONLY-NOSUMMARY'
        }),
        task({
          id: 't_empty_summary',
          title: 'Card with empty summary',
          assignee: null,
          latest_summary: '   '
        })
      ]
    },
    { name: 'todo', tasks: [] }
  ],
  tenants: [],
  assignees: ['builder', 'writer'],
  latest_event_id: 1,
  now: 0
}

// The list route is body-less by design: `fetchBoard` hands the UI tasks with
// `latest_summary` only. Nothing here may reach for `body` (2.9% of tasks have
// no summary at all, and the drawer is the one place body text lives).
vi.mock('./api', async importOriginal => ({
  ...(await importOriginal<typeof KanbanApi>()),
  fetchBoard: vi.fn(async () => board),
  fetchBoards: vi.fn(async () => ({ boards: [], current: '' })),
  fetchProfiles: vi.fn(async () => ({ profiles: [] })),
  fetchProjects: vi.fn(async () => ({ projects: [] }))
}))

let client: QueryClient
let disposeLocales: () => void = () => undefined

beforeEach(() => {
  client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  disposeLocales = registerPluginLocales('kanban', KANBAN_LOCALES)
})

afterEach(() => {
  cleanup()
  client.clear()
  disposeLocales()
  vi.clearAllMocks()
  vi.restoreAllMocks()
})

const renderBoard = () =>
  render(
    <QueryClientProvider client={client}>
      <KanbanBoardPage />
    </QueryClientProvider>
  )

describe('cardPreview', () => {
  it('uses the summary the list payload carries', () => {
    expect(cardPreview(task({ latest_summary: 'Working on it' }), PLACEHOLDER)).toBe('Working on it')
    expect(cardPreview(task({ latest_summary: '  padded  ' }), PLACEHOLDER)).toBe('padded')
  })

  it.each([
    ['absent', undefined],
    ['null', null],
    ['empty', ''],
    ['whitespace', ' \n\t ']
  ])('falls back to the explicit placeholder when the summary is %s', (_label, latest_summary) => {
    expect(cardPreview(task({ latest_summary, body: 'legacy body text' }), PLACEHOLDER)).toBe(PLACEHOLDER)
  })
})

describe('matchesQuickFilter', () => {
  const card = task({ id: 't_abc123', title: 'Fix the preview', assignee: 'builder', body: 'BODYONLY-TERM' })

  it.each([
    ['title', 'PREVIEW'],
    ['title substring', 'the prev'],
    ['id', 't_abc123'],
    ['assignee', 'builder']
  ])('matches on %s', (_label, query) => {
    expect(matchesQuickFilter(card, query, '', '')).toBe(true)
  })

  it('does not search body text — the list payload no longer carries it', () => {
    expect(matchesQuickFilter(card, 'BODYONLY-TERM', '', '')).toBe(false)
  })

  it('trims and folds case, and still honours the tenant/assignee filters', () => {
    expect(matchesQuickFilter(card, '  FIX  ', '', '')).toBe(true)
    expect(matchesQuickFilter(card, '', 'team-a', '')).toBe(false)
    expect(matchesQuickFilter(task({ ...card, tenant: 'team-a' }), '', 'team-a', '')).toBe(true)
    expect(matchesQuickFilter(card, '', '', 'writer')).toBe(false)
    expect(matchesQuickFilter(card, '', '', 'builder')).toBe(true)
  })
})

describe('kanban board card previews', () => {
  it('renders a non-blank preview on every card and never leaks body text', async () => {
    const errors = vi.spyOn(console, 'error').mockImplementation(() => undefined)

    renderBoard()

    expect(await screen.findByText('Card with summary')).toBeTruthy()
    expect(screen.getByText('Shipped the preview fix')).toBeTruthy()

    // Both summary-less cards (null + whitespace-only) show the exact placeholder.
    expect(en.noSummary).toBe(PLACEHOLDER)
    expect(screen.getAllByText(PLACEHOLDER)).toHaveLength(2)

    // The route ships no body, so nothing may fall back to one — and no card
    // preview may render an empty line or the string `undefined`.
    expect(screen.queryByText(/BODYONLY/)).toBeNull()
    expect(screen.queryByText('undefined')).toBeNull()

    // Baseline: mounting the board logs no console errors.
    expect(errors).not.toHaveBeenCalled()
  })

  it('quick-filter reaches title, id and assignee — and stops at body', async () => {
    renderBoard()

    const search = await screen.findByPlaceholderText(en.filterCards)
    const change = (value: string) => fireEvent.change(search, { target: { value } })

    change('CARD WITHOUT')
    expect(screen.queryByText('Card with summary')).toBeNull()
    expect(screen.getByText('Card without summary')).toBeTruthy()

    change('t_summary')
    expect(screen.getByText('Card with summary')).toBeTruthy()
    expect(screen.queryByText('Card without summary')).toBeNull()

    change('  builder  ')
    expect(screen.getByText('Card without summary')).toBeTruthy()
    expect(screen.queryByText('Card with summary')).toBeNull()

    // A body-only term matches nothing: the haystack is title/id/assignee.
    change('BODYONLY-NOSUMMARY')
    expect(screen.queryByText('Card without summary')).toBeNull()
    expect(screen.queryByText('Card with summary')).toBeNull()
    expect(screen.getByText(en.noMatch)).toBeTruthy()
  })
})
