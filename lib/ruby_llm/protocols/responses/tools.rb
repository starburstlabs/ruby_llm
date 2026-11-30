# frozen_string_literal: true

module RubyLLM
  module Protocols
    class Responses
      # Tools methods of the OpenAI Responses API. Function definitions are
      # flat rather than nested under a `function` key.
      module Tools
        module_function

        NATIVE_TOOL_SEARCH = { type: 'tool_search' }.freeze
        RESERVED_NAMESPACES = %w[computer browser].freeze

        def tool_for(tool)
          definition = {
            type: 'function',
            name: tool.name,
            description: tool.description,
            parameters: ChatCompletions::Tools.parameters_schema_for(tool),
            strict: false
          }
          definition[:defer_loading] = true if deferred?(tool)

          return definition if tool.provider_options.empty?

          RubyLLM::Support::Utils.deep_merge(definition, tool.provider_options)
        end

        def render_tools(tools)
          search = RubyLLM::Tools::Search.for_deferred(tools)
          ordinary, namespaced = tools.values.partition { |tool| tool.namespace.nil? }
          groups = namespaced.group_by(&:namespace).map { |namespace, members| render_namespace(namespace, members) }
          ordinary.map { |tool| tool.equal?(search) ? render_search_declaration(tool) : tool_for(tool) } + groups
        end

        def render_namespace(namespace, members)
          if RESERVED_NAMESPACES.include?(namespace)
            raise Error, "The namespace \"#{namespace}\" is reserved by the Responses API, which drops its " \
                         'functions; choose another namespace'
          end

          { type: 'namespace', name: namespace, description: members.filter_map(&:namespace_description).first,
            tools: members.map { |tool| tool_for(tool) } }.compact
        end

        def render_search_declaration(tool)
          declaration = { type: NATIVE_TOOL_SEARCH[:type], execution: 'client', description: tool.description,
                          parameters: ChatCompletions::Tools.parameters_schema_for(tool) }
          RubyLLM::Support::Utils.deep_merge(declaration, tool.provider_options)
        end

        def deferred?(tool)
          tool.is_a?(RubyLLM::Tool::Deferred)
        end

        # Tool search loads a deferred function declared outside any
        # namespace under a namespace of its own name, and the API refuses a
        # call to it that lacks the namespace.
        def namespace_searched_calls(input, tools)
          searched = tools.each_value.filter_map { |tool| tool.name.to_s if deferred?(tool) && tool.namespace.nil? }
          input.map { |item| searched_call?(item, searched) ? item.merge(namespace: item[:name]) : item }
        end

        def searched_call?(item, searched)
          item.is_a?(Hash) && item[:type] == 'function_call' && item[:namespace].nil? && searched.include?(item[:name])
        end

        # The API requires a search tool next to deferred tools, and rejects
        # search items in the input of a request that declares none.
        def apply_tool_search(payload, _tools = {})
          tools = Array(payload[:tools])
          return payload if tools.any? { |tool| search_tool?(tool) }
          return payload.merge(tools: tools + [NATIVE_TOOL_SEARCH.dup]) if defers_loading?(tools)

          payload.merge(input: without_tool_search_items(payload[:input]))
        end

        # A search output carries only tool definitions, so its text and then
        # its attachments ride user items right after it.
        def without_tool_search_items(input)
          items = input.dup
          kept = []
          while (item = items.shift)
            type = item[:type] || item['type']
            next kept << item unless Chat::TOOL_SEARCH_ITEM_TYPES.include?(type)
            next unless type == 'tool_search_output'

            id = item[:call_id] || item['call_id']
            [Chat.search_result_label(id), Chat.tool_attachments_label(id)].each do |label|
              items.shift if labeled_user_item?(items.first, label)
            end
          end
          kept
        end

        def labeled_user_item?(item, label)
          part = Array(item[:content] || item['content']).first if item && (item[:role] || item['role']) == 'user'
          part.is_a?(Hash) && part.transform_keys(&:to_sym) == { type: 'input_text', text: label }
        end

        # A web search reports the pages it found only when the request asks
        # for them, and services on this wire format that lack this include
        # value reject the whole request, so each one opts in.
        WEB_SEARCH_TOOL_TYPES = %w[web_search web_search_preview].freeze
        WEB_SEARCH_SOURCES = 'web_search_call.action.sources'

        def apply_provider_tools(*)
          payload = super
          return payload unless web_search_sources?
          return payload unless Array(payload[:tools]).any? { |tool| web_search_tool?(tool) }

          payload.merge(include: Array(payload[:include]) | [WEB_SEARCH_SOURCES])
        end

        def web_search_tool?(tool)
          WEB_SEARCH_TOOL_TYPES.include?(tool[:type] || tool['type'])
        end

        def defers_loading?(tools)
          tools.any? do |tool|
            tool[:defer_loading] || tool['defer_loading'] || defers_loading?(Array(tool[:tools] || tool['tools']))
          end
        end

        def search_tool?(tool)
          (tool[:type] || tool['type']) == NATIVE_TOOL_SEARCH[:type]
        end

        def build_tool_choice(tool_choice, tools)
          search = RubyLLM::Tools::Search.for_deferred(tools)
          return { type: NATIVE_TOOL_SEARCH[:type] } if search && tool_choice == search.qualified_name.to_sym

          case tool_choice
          when :auto, :none, :required
            tool_choice
          else
            {
              type: 'function',
              name: tool_choice
            }
          end
        end
      end
    end
  end
end
