# frozen_string_literal: true

require 'rails_helper'

RSpec.describe RubyLLM::ActiveRecord::ToolCallMethods do
  before(:all) do # rubocop:disable RSpec/BeforeAfterAll
    ActiveRecord::Migration.suppress_messages do
      ActiveRecord::Migration.create_table :tool_call_methods_full_rows, force: true do |t|
        t.references :message
        t.references :result
        t.string :tool_call_id
        t.string :provider_call_id
        t.string :name
        t.string :namespace
        t.text :thought_signature
        t.boolean :remote, default: false
        t.json :arguments
        t.json :mcp_state
        t.datetime :claimed_until
        t.timestamps
      end

      ActiveRecord::Migration.create_table :tool_call_methods_lean_rows, force: true do |t|
        t.references :message
        t.references :result
        t.string :tool_call_id
        t.string :name
        t.json :arguments
        t.timestamps
      end
    end
  end

  after(:all) do # rubocop:disable RSpec/BeforeAfterAll
    ActiveRecord::Migration.suppress_messages do
      ActiveRecord::Migration.drop_table :tool_call_methods_lean_rows, if_exists: true
      ActiveRecord::Migration.drop_table :tool_call_methods_full_rows, if_exists: true
    end
  end

  let(:full_class) do
    Class.new(ActiveRecord::Base) do
      self.table_name = 'tool_call_methods_full_rows'
      include RubyLLM::ActiveRecord::ToolCallMethods
    end
  end

  let(:lean_class) do
    Class.new(ActiveRecord::Base) do
      self.table_name = 'tool_call_methods_lean_rows'
      include RubyLLM::ActiveRecord::ToolCallMethods
    end
  end

  it 'adds no associations or validations to the including model' do
    expect(full_class.reflect_on_all_associations).to be_empty
    expect(full_class.validators).to be_empty
  end

  it 'converts a full row to a RubyLLM::ToolCall' do
    row = full_class.create!(
      tool_call_id: 'call_1',
      provider_call_id: 'prov_1',
      name: 'weather',
      namespace: 'meteo',
      arguments: { 'city' => 'Berlin' },
      thought_signature: 'sig_abc',
      remote: true
    )

    llm_call = row.to_llm
    expect(llm_call).to be_a(RubyLLM::ToolCall)
    expect(llm_call).to have_attributes(
      id: 'call_1',
      provider_call_id: 'prov_1',
      name: 'weather',
      namespace: 'meteo',
      arguments: { 'city' => 'Berlin' },
      malformed_arguments: nil,
      thought_signature: 'sig_abc',
      remote?: true
    )
  end

  it 'coerces malformed, empty, non-Hash, or nil arguments to an empty Hash and preserves malformed_arguments' do
    malformed = full_class.create!(tool_call_id: 'call_bad', name: 'weather', arguments: '{"city":')
    blank = full_class.create!(tool_call_id: 'call_blank', name: 'weather', arguments: '')
    array_args = full_class.create!(tool_call_id: 'call_arr', name: 'weather', arguments: [1, 2])
    empty = full_class.create!(tool_call_id: 'call_nil', name: 'weather', arguments: nil)

    expect(malformed.arguments).to eq({})
    expect(malformed.malformed_arguments).to eq('{"city":')
    expect(malformed.to_llm).to have_attributes(arguments: {}, malformed_arguments: '{"city":')

    expect(blank.arguments).to eq({})
    expect(blank.malformed_arguments).to eq('')

    expect(array_args.arguments).to eq({})
    expect(array_args.malformed_arguments).to be_nil

    expect(empty.arguments).to eq({})
    expect(empty.malformed_arguments).to be_nil
  end

  it 'reports running? and paused? accurately on full and lean tables' do
    running = full_class.create!(tool_call_id: 'call_run', name: 'weather', claimed_until: 1.minute.from_now)
    expired = full_class.create!(tool_call_id: 'call_exp', name: 'weather', claimed_until: 1.minute.ago)
    answered = full_class.create!(tool_call_id: 'call_done', name: 'weather', result_id: 99,
                                  claimed_until: 1.minute.from_now)
    paused = full_class.create!(tool_call_id: 'call_wait', name: 'weather', mcp_state: { 'requests' => [] })
    lean = lean_class.create!(tool_call_id: 'call_lean', name: 'weather', arguments: { 'error' => 'boom' })

    expect(running).to be_running
    expect(expired).not_to be_running
    expect(answered).not_to be_running
    expect(paused).to be_paused
    expect(running).not_to be_paused

    expect(lean).not_to be_running
    expect(lean).not_to be_paused
    expect(lean.tool_error_message).to eq('boom')
    expect(lean.to_llm).to have_attributes(
      id: 'call_lean',
      name: 'weather',
      namespace: nil,
      thought_signature: nil,
      remote?: false
    )
  end
end
